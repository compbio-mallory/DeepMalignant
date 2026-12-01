from __future__ import annotations
import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


def read_lines(path: str) -> list[str]:
    with open(path, "r") as f:
        return [x.strip() for x in f if x.strip()]


def strip_quotes(x: str) -> str:
    x = str(x).strip()
    if len(x) >= 2 and ((x[0] == '"' and x[-1] == '"') or (x[0] == "'" and x[-1] == "'")):
        x = x[1:-1]
    return x.strip()


def norm_gene(x: str) -> str:
    x = strip_quotes(x)
    x = x.split(".")[0]
    x = x.upper()
    return x


def reconstruct_feature_gene_names(genes_txt: str, sig_genes_txt: str) -> tuple[list[str], list[int]]:
    """
    Reconstruct the exact feature-gene order used in build_graph_inputs_v4_cnaedge_rawcos.py

    Returns:
      feat_gene_names: gene names in the same order as rna_feat columns
      feat_gene_idx: original column indices in Genes.txt
    """
    genes_raw = read_lines(genes_txt)
    genes = [strip_quotes(g) for g in genes_raw]
    genes_norm = [norm_gene(g) for g in genes]

    sig_raw = read_lines(sig_genes_txt)
    sig_norm = set(norm_gene(s) for s in sig_raw)

    idx = [i for i, gn in enumerate(genes_norm) if gn in sig_norm]
    feat_gene_names = [genes[i] for i in idx]

    return feat_gene_names, idx


def load_npz_features(npz_path: str):
    z = np.load(npz_path, allow_pickle=True)
    keys = set(z.files)

    if "rna_feat" in keys:
        X = z["rna_feat"]
    elif "x" in keys:
        X = z["x"]
    else:
        raise KeyError(f"NPZ missing RNA features. Found keys={sorted(keys)}")

    if "cell_names" in keys:
        cell_names = z["cell_names"].astype(str)
    elif "cells" in keys:
        cell_names = z["cells"].astype(str)
    else:
        cell_names = None

    params = None
    if "params" in keys:
        p = z["params"]
        try:
            if isinstance(p, np.ndarray) and p.shape == ():
                p = p.item()
            if isinstance(p, (bytes, str)):
                params = json.loads(p.decode() if isinstance(p, bytes) else p)
            elif isinstance(p, dict):
                params = p
            else:
                params = json.loads(str(p))
        except Exception:
            params = {"raw_params": str(p)}

    return np.asarray(X, dtype=np.float32), cell_names, params


def load_latent(latent_tsv: str) -> np.ndarray:
    Z = np.loadtxt(latent_tsv, delimiter="\t")
    Z = np.asarray(Z, dtype=np.float32)
    if Z.ndim == 1:
        Z = Z[:, None]
    return Z


def load_cells_txt(cells_txt: str) -> np.ndarray:
    with open(cells_txt, "r") as f:
        return np.array([line.strip() for line in f if line.strip()], dtype=str)


def pearson_corr_matrix(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """
    X: (N, G)
    Z: (N, D)
    returns Corr: (G, D)
    """
    if X.shape[0] != Z.shape[0]:
        raise ValueError(f"Cell count mismatch: X has {X.shape[0]} rows, Z has {Z.shape[0]} rows")

    Xc = X - X.mean(axis=0, keepdims=True)
    Zc = Z - Z.mean(axis=0, keepdims=True)

    Xsd = Xc.std(axis=0, ddof=0, keepdims=True)
    Zsd = Zc.std(axis=0, ddof=0, keepdims=True)

    Xsd[Xsd < 1e-12] = np.nan
    Zsd[Zsd < 1e-12] = np.nan

    Xn = Xc / Xsd
    Zn = Zc / Zsd

    corr = (Xn.T @ Zn) / X.shape[0]   # (G,D)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--latent_tsv", required=True)
    ap.add_argument("--cells_txt", required=True)
    ap.add_argument("--genes_txt", required=True)
    ap.add_argument("--sig_genes_txt", required=True)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load model inputs / outputs
    X, npz_cells, npz_params = load_npz_features(args.npz)
    Z = load_latent(args.latent_tsv)
    run_cells = load_cells_txt(args.cells_txt)

    if npz_cells is not None:
        if len(npz_cells) != len(run_cells):
            raise ValueError(f"npz cell_names length {len(npz_cells)} != cells.txt length {len(run_cells)}")
        if not np.array_equal(npz_cells, run_cells):
            raise ValueError("Cell order mismatch between NPZ cell_names and run.cells.txt")

    if X.shape[0] != len(run_cells):
        raise ValueError(f"Feature rows {X.shape[0]} != cells.txt length {len(run_cells)}")
    if Z.shape[0] != len(run_cells):
        raise ValueError(f"Latent rows {Z.shape[0]} != cells.txt length {len(run_cells)}")

    # Recover feature gene names in correct order
    feat_gene_names, feat_idx = reconstruct_feature_gene_names(args.genes_txt, args.sig_genes_txt)

    if len(feat_gene_names) != X.shape[1]:
        raise ValueError(
            f"Recovered {len(feat_gene_names)} feature genes from Genes.txt/signatures, "
            f"but NPZ has {X.shape[1]} feature columns. Check matching logic."
        )

    # Compute gene x latent-dim correlation
    corr = pearson_corr_matrix(X, Z)   # (G,D)
    n_genes, n_dims = corr.shape

    # Save full correlation matrix
    corr_df = pd.DataFrame(
        corr,
        index=feat_gene_names,
        columns=[f"dim_{i}" for i in range(n_dims)]
    )
    corr_df.to_csv(outdir / "gene_by_dim_pearson_corr.tsv", sep="\t", index=True)

    # Top-k per dimension
    top_rows = []
    all_selected_genes = []

    for d in range(n_dims):
        r = corr[:, d]
        order = np.argsort(-np.abs(r))[:args.top_k]

        for rank, gi in enumerate(order, start=1):
            g = feat_gene_names[gi]
            top_rows.append({
                "dimension": f"dim_{d}",
                "rank": rank,
                "gene": g,
                "corr": float(r[gi]),
                "abs_corr": float(abs(r[gi])),
                "feature_col": int(gi),
                "genes_txt_col": int(feat_idx[gi]),
            })
            all_selected_genes.append(g)

    top_df = pd.DataFrame(top_rows)
    top_df.to_csv(outdir / f"top{args.top_k}_genes_per_dimension.tsv", sep="\t", index=False)

    # Union set
    union_genes = sorted(set(all_selected_genes))
    union_df = pd.DataFrame({
        "gene": union_genes
    })
    union_df.to_csv(outdir / f"top{args.top_k}_union_genes.txt", sep="\t", index=False, header=False)

    # Frequency across dimensions
    gene_counter = Counter(all_selected_genes)
    freq_rows = [{"gene": g, "n_dimensions_selected": gene_counter[g]} for g in sorted(gene_counter)]
    freq_df = pd.DataFrame(freq_rows).sort_values(
        by=["n_dimensions_selected", "gene"], ascending=[False, True]
    )
    freq_df.to_csv(outdir / f"top{args.top_k}_gene_selection_frequency.tsv", sep="\t", index=False)

    recurrent_df = freq_df[freq_df["n_dimensions_selected"] >= 2].copy()
    recurrent_df.to_csv(outdir / f"top{args.top_k}_genes_selected_in_at_least_2_dims.tsv", sep="\t", index=False)

    # Summary
    summary = {
        "npz": args.npz,
        "latent_tsv": args.latent_tsv,
        "cells_txt": args.cells_txt,
        "genes_txt": args.genes_txt,
        "sig_genes_txt": args.sig_genes_txt,
        "top_k": int(args.top_k),
        "n_cells": int(X.shape[0]),
        "n_input_features": int(X.shape[1]),
        "n_latent_dims": int(Z.shape[1]),
        "raw_selections": int(args.top_k * Z.shape[1]),
        "union_size": int(len(union_genes)),
        "n_genes_selected_in_at_least_2_dims": int((freq_df["n_dimensions_selected"] >= 2).sum()),
        "npz_params": npz_params,
    }

    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(outdir / "summary.txt", "w") as f:
        f.write(f"top_k\t{args.top_k}\n")
        f.write(f"n_cells\t{X.shape[0]}\n")
        f.write(f"n_input_features\t{X.shape[1]}\n")
        f.write(f"n_latent_dims\t{Z.shape[1]}\n")
        f.write(f"raw_selections\t{args.top_k * Z.shape[1]}\n")
        f.write(f"union_size\t{len(union_genes)}\n")
        f.write(f"n_genes_selected_in_at_least_2_dims\t{(freq_df['n_dimensions_selected'] >= 2).sum()}\n")

    print("[OK] Wrote:")
    print(f"  {outdir / 'gene_by_dim_pearson_corr.tsv'}")
    print(f"  {outdir / f'top{args.top_k}_genes_per_dimension.tsv'}")
    print(f"  {outdir / f'top{args.top_k}_union_genes.txt'}")
    print(f"  {outdir / f'top{args.top_k}_gene_selection_frequency.tsv'}")
    print(f"  {outdir / f'top{args.top_k}_genes_selected_in_at_least_2_dims.tsv'}")
    print(f"  {outdir / 'summary.json'}")
    print(f"  {outdir / 'summary.txt'}")
    print("")
    print(f"[SUMMARY] top_k={args.top_k} dims={Z.shape[1]} raw={args.top_k * Z.shape[1]} union={len(union_genes)}")


if __name__ == "__main__":
    main()