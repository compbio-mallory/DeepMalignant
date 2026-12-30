#!/usr/bin/env python3
"""
Build a perturbed DeepMalignant input by dropping feature columns from the
sample's base inputs.npz (graph untouched).

Exactly equivalent to rebuilding with build_graph_inputs_v4_cnaedge_rawcos.py
from a reduced signature list: that builder CP10k-normalizes over ALL genes
first, then keeps Genes.txt-ordered columns whose norm_gene() is in the
signature set, and the CNA graph does not depend on the signature.

  pathway mode: kept = master minus pathway genes, parsed and matched exactly
                as make_reduced_sig_from_pathway.py does (imported from it)
  null mode   : kept = master minus random.Random(seed).sample(master, k)
                (same draw as make_random_reduced_sig_same_k.py)
"""
import argparse, json, random, sys
import numpy as np
from make_reduced_sig_from_pathway import read_pathway_genes  # needs PYTHONPATH=$ROOT


def strip_quotes(x):
    return x.strip().strip('"').strip("'")


def norm_gene(x):
    return strip_quotes(x).split(".")[0].upper()


def read_lines(p):
    with open(p) as f:
        return [x.strip() for x in f if x.strip()]


def base_gene_list(genes_txt, master):
    master_norm = {norm_gene(g) for g in master}
    genes = [strip_quotes(g) for g in read_lines(genes_txt)]
    return [g for g in genes if norm_gene(g) in master_norm]


def kept_master(master, pathway_file=None, k=None, seed=None):
    master = list(dict.fromkeys(master))
    if pathway_file:
        pn = {norm_gene(g) for g in read_pathway_genes(pathway_file)}
        removed = [g for g in master if norm_gene(g) in pn]
    else:
        removed = sorted(random.Random(seed).sample(master, k))
    rs = set(removed)
    return [g for g in master if g not in rs], removed


def keep_columns(base_genes, kept):
    kn = {norm_gene(g) for g in kept}
    return [j for j, g in enumerate(base_genes) if norm_gene(g) in kn]


def build(base_npz, base_genes, master, pathway_file=None, k=None, seed=None):
    d = dict(np.load(base_npz, allow_pickle=True))
    if d["rna_feat"].shape[1] != len(base_genes):
        raise ValueError(f"{base_npz}: rna_feat has {d['rna_feat'].shape[1]} cols, "
                         f"reconstructed gene list has {len(base_genes)}")
    kept, removed = kept_master(master, pathway_file, k, seed)
    idx = keep_columns(base_genes, kept)
    d["rna_feat"] = np.ascontiguousarray(d["rna_feat"][:, idx])
    try:
        par = json.loads(str(d["params"]))
        par["rna_features"]["n_genes"] = len(idx)
        par["perturbation"] = {"pathway_file": pathway_file, "k": k, "seed": seed}
        d["params"] = np.array(json.dumps(par))
    except Exception:
        pass
    meta = {"pathway_file": pathway_file, "k": k, "seed": seed,
            "removed_from_master": len(removed),
            "base_cols": len(base_genes), "kept_cols": len(idx),
            "removed_cols": len(base_genes) - len(idx), "removed_genes": removed}
    return d, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_npz", required=True)
    ap.add_argument("--base_genes", required=True, help="per-sample base_genes.txt from prep")
    ap.add_argument("--master_sig", required=True)
    ap.add_argument("--pathway_file", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--gene_seed", type=int, default=None)
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--out_meta", required=True)
    a = ap.parse_args()
    if not a.pathway_file and (a.k is None or a.gene_seed is None):
        sys.exit("need --pathway_file or (--k and --gene_seed)")
    d, meta = build(a.base_npz, read_lines(a.base_genes), read_lines(a.master_sig),
                    a.pathway_file, a.k, a.gene_seed)
    np.savez_compressed(a.out_npz, **d)
    with open(a.out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[OK] {a.out_npz}: kept {meta['kept_cols']}/{meta['base_cols']} cols "
          f"(removed {meta['removed_cols']}; {meta['removed_from_master']} from master)")


if __name__ == "__main__":
    main()
