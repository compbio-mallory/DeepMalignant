#!/usr/bin/env python3

import argparse
import os
import sys
import time
from io import StringIO
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.patches import Patch
from scipy.io import mmread
from scipy import sparse


BIOMART_URLS = [
    "https://jul2023.archive.ensembl.org/biomart/martservice",
    "https://may2024.archive.ensembl.org/biomart/martservice",
    "https://www.ensembl.org/biomart/martservice",
    "https://useast.ensembl.org/biomart/martservice",
    "https://asia.ensembl.org/biomart/martservice",
]

BM_HEADER_MAP = {
    "Gene name": "external_gene_name",
    "Chromosome/scaffold name": "chromosome_name",
    "Gene start (bp)": "start_position",
    "Gene end (bp)": "end_position",
}


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


def strip_quotes(x):
    x = str(x).strip()
    if len(x) >= 2 and ((x[0] == '"' and x[-1] == '"') or (x[0] == "'" and x[-1] == "'")):
        x = x[1:-1]
    return x.strip()


def norm_gene(x):
    x = strip_quotes(x)
    x = x.split(".")[0]
    return x


def normalize_chr(c):
    if pd.isna(c):
        return "NA"
    c = str(c).strip()
    if c.lower().startswith("chr"):
        c = c[3:]
    if c in [str(i) for i in range(1, 23)] + ["X"]:
        return c
    return "NA"


def chr_sort_key(c):
    c = normalize_chr(c)
    if c.isdigit():
        return (int(c), "")
    if c == "X":
        return (23, "")
    return (99, c)


def build_biomart_xml(gene_names):
    value = ",".join(gene_names)
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE Query>
<Query virtualSchemaName="default" formatter="TSV" header="1" uniqueRows="1" count="" datasetConfigVersion="0.6">
  <Dataset name="hsapiens_gene_ensembl" interface="default">
    <Filter name="external_gene_name" value="{value}"/>
    <Attribute name="external_gene_name"/>
    <Attribute name="chromosome_name"/>
    <Attribute name="start_position"/>
    <Attribute name="end_position"/>
  </Dataset>
</Query>"""
    return xml


def fetch_gene_coords_biomart(genes, chunk_size=250, sleep_s=0.2):
    genes = [g for g in genes if isinstance(g, str) and g and g != "nan"]
    genes = list(dict.fromkeys(genes))

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/plain,text/tab-separated-values,text/*,*/*",
    }

    all_rows = []

    for i in range(0, len(genes), chunk_size):
        chunk = genes[i:i + chunk_size]
        xml = build_biomart_xml(chunk)
        q = quote(xml, safe="")
        got = None
        last_err = None

        for base in BIOMART_URLS:
            url = f"{base}?query={q}"
            try:
                r = requests.get(url, headers=headers, timeout=90)
                if r.status_code != 200:
                    last_err = f"{base} HTTP {r.status_code}"
                    continue

                text = r.text.strip()

                if (
                    text.lower().startswith("<html")
                    or "<head" in text[:200].lower()
                    or text.startswith("Query ERROR")
                    or "BioMart::Exception" in text
                    or "Could not connect to mysql database" in text
                ):
                    last_err = f"{base} returned BioMart error: {text[:200]}"
                    continue

                got = text
                break

            except Exception as ex:
                last_err = f"{base} failed: {ex}"

        if got is None:
            raise RuntimeError(
                f"BioMart failed for chunk {i}-{i + len(chunk)}. Last error: {last_err}"
            )

        df = pd.read_csv(StringIO(got), sep="\t")
        df = df.rename(columns={c: BM_HEADER_MAP.get(c, c) for c in df.columns})

        expected = {"external_gene_name", "chromosome_name", "start_position", "end_position"}
        if not expected.issubset(df.columns):
            raise RuntimeError(f"BioMart result missing expected columns. Got: {list(df.columns)}")

        all_rows.append(df)
        time.sleep(sleep_s)

    out = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    out["chromosome_name"] = out["chromosome_name"].map(normalize_chr)
    out = out[out["chromosome_name"].isin([str(i) for i in range(1, 23)] + ["X"])].copy()
    out["start_position"] = pd.to_numeric(out["start_position"], errors="coerce")
    out["end_position"] = pd.to_numeric(out["end_position"], errors="coerce")
    out = out.dropna(subset=["start_position"])
    out = out.sort_values(["external_gene_name", "start_position"]).drop_duplicates(
        "external_gene_name", keep="first"
    )
    return out


def load_cache(cache_path):
    if cache_path and os.path.exists(cache_path):
        df = pd.read_csv(cache_path, sep="\t")
        df = df.rename(columns={c: BM_HEADER_MAP.get(c, c) for c in df.columns})

        for col in ["external_gene_name", "chromosome_name", "start_position", "end_position"]:
            if col not in df.columns:
                df[col] = np.nan

        df["chromosome_name"] = df["chromosome_name"].map(normalize_chr)
        df["start_position"] = pd.to_numeric(df["start_position"], errors="coerce")
        df["end_position"] = pd.to_numeric(df["end_position"], errors="coerce")

        return df[
            ["external_gene_name", "chromosome_name", "start_position", "end_position"]
        ].copy()

    return pd.DataFrame(
        columns=["external_gene_name", "chromosome_name", "start_position", "end_position"]
    )


def save_cache(df, cache_path):
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True) if os.path.dirname(cache_path) else None
        df.to_csv(cache_path, sep="\t", index=False)


def get_gene_coords(genes, cache_path):
    cache = load_cache(cache_path)

    valid_chr = [str(i) for i in range(1, 23)] + ["X"]
    valid_cache = cache[
        cache["chromosome_name"].isin(valid_chr)
        & cache["start_position"].notna()
    ].copy()

    cached_genes = set(valid_cache["external_gene_name"].astype(str).tolist())
    need = [g for g in genes if g not in cached_genes]

    if need:
        eprint(f"[WARN] {len(need)} genes not found in cache. Skipping them to avoid BioMart fetch.")
        eprint(f"[INFO] using {len(cached_genes)} cached genes from: {cache_path}")
        return valid_cache

    eprint(f"[INFO] all genes found in cache: {cache_path}")
    return valid_cache
    # if need:
    #     eprint(f"[INFO] fetching {len(need)} genes from Ensembl BioMart...")
    #     fetched = fetch_gene_coords_biomart(need)
    #     merged = pd.concat([valid_cache, fetched], ignore_index=True)
    #     merged = merged.sort_values(["external_gene_name", "start_position"]).drop_duplicates(
    #         "external_gene_name", keep="first"
    #     )
    #     save_cache(merged, cache_path)
    #     return merged

    # eprint(f"[INFO] all genes found in cache: {cache_path}")
    # return valid_cache


def read_lines(path):
    with open(path) as f:
        return [x.strip() for x in f if x.strip()]


def load_genes_txt(path):
    return [norm_gene(x) for x in read_lines(path)]


def load_cells_order(path):
    return [x.strip() for x in read_lines(path)]


def load_predicted_labels(pred_tsv):
    df = pd.read_csv(pred_tsv, sep="\t")

    if "cell_name" not in df.columns or "pred_is_tumor" not in df.columns:
        raise ValueError(f"{pred_tsv} must contain cell_name and pred_is_tumor")

    df = df[["cell_name", "pred_is_tumor"]].copy()
    df["pred_is_tumor"] = pd.to_numeric(
        df["pred_is_tumor"], errors="coerce"
    ).fillna(0).astype(int)

    return df


def orient_matrix(mat, n_genes, n_cells):
    if mat.shape == (n_genes, n_cells):
        return mat.tocsr()

    if mat.shape == (n_cells, n_genes):
        return mat.T.tocsr()

    raise ValueError(
        f"Cannot orient matrix: shape={mat.shape}, "
        f"expected either ({n_genes},{n_cells}) or ({n_cells},{n_genes})"
    )


def cp10k_log1p_sparse(mat_gxc):
    col_sums = np.asarray(mat_gxc.sum(axis=0)).ravel()
    col_sums[col_sums == 0] = 1.0

    scale = 1e4 / col_sums
    norm = mat_gxc.multiply(scale)
    norm.data = np.log1p(norm.data)

    return norm.tocsr()


def load_sample_expr(genes_txt, mtx_path, cells_order_path, pred_tsv, sample_name):
    genes = load_genes_txt(genes_txt)
    cells = load_cells_order(cells_order_path)
    preds = load_predicted_labels(pred_tsv)

    eprint(f"[INFO] loading {sample_name}: {mtx_path}")

    mat = sparse.csr_matrix(mmread(mtx_path))
    mat = orient_matrix(mat, len(genes), len(cells))
    mat = cp10k_log1p_sparse(mat).tocsr()

    pred_cells = preds["cell_name"].astype(str).tolist()
    cell_to_idx = {c: i for i, c in enumerate(cells)}

    keep_cells = [c for c in pred_cells if c in cell_to_idx]

    if len(keep_cells) == 0:
        raise ValueError(
            f"No overlapping cells between expression and prediction files for {sample_name}"
        )

    keep_idx = [cell_to_idx[c] for c in keep_cells]

    sub = mat[:, keep_idx].toarray().astype(np.float32)
    expr = pd.DataFrame(sub, index=genes, columns=keep_cells)

    expr = expr.groupby(expr.index).mean()

    meta = preds[preds["cell_name"].isin(keep_cells)].copy()
    meta["sample"] = sample_name
    meta["label"] = meta["pred_is_tumor"].map({1: "Tumor", 0: "Normal"})
    meta = meta[["cell_name", "sample", "pred_is_tumor", "label"]].copy()

    return expr, meta


def compute_chr_blocks(chr_vec):
    centers, labels, boundaries = [], [], []
    start = 0

    for i in range(1, len(chr_vec) + 1):
        if i == len(chr_vec) or chr_vec[i] != chr_vec[i - 1]:
            end = i
            centers.append((start + end - 1) / 2.0)
            labels.append(chr_vec[i - 1])
            boundaries.append(end - 0.5)
            start = i

    return centers, labels, boundaries


def robust_clip(x, q=99.0):
    v = np.nanpercentile(np.abs(x), q)
    return max(v, 1e-6)


def smooth_genes_moving_average(disp, window=50):
    if window is None or window <= 1:
        return disp

    min_periods = max(5, window // 5)

    return (
        disp.T
        .rolling(window=window, axis=1, center=True, min_periods=min_periods)
        .mean()
        .T
        .fillna(0)
    )


def order_cells(meta, seed=1):
    ordered_parts = []

    # Tumor on top, normal on bottom.
    # Within each label, separate by sample.
    for label in ["Tumor", "Normal"]:
        for sample in ["PDAC_A", "PDAC_B"]:
            part = meta[(meta["sample"] == sample) & (meta["label"] == label)].copy()

            if label == "Normal":
                part = part.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            else:
                part = part.sort_values("cell_name").reset_index(drop=True)

            ordered_parts.append(part)

    return pd.concat(ordered_parts, axis=0, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--genes_txt", required=True)

    ap.add_argument("--mtx_a", required=True)
    ap.add_argument("--cells_order_a", required=True)
    ap.add_argument("--pred_a", required=True)

    ap.add_argument("--mtx_b", required=True)
    ap.add_argument("--cells_order_b", required=True)
    ap.add_argument("--pred_b", required=True)

    ap.add_argument("--out_png", required=True)
    ap.add_argument("--cache", default="gene_coords_cache.tsv")
    ap.add_argument("--dpi", type=int, default=250)

    ap.add_argument("--title", default="Normalized expression")

    ap.add_argument(
        "--no_center",
        action="store_true",
        help="Plot raw CP10k+log1p values without gene-centering."
    )

    ap.add_argument(
        "--clip",
        type=float,
        default=None,
        help="Manual clip value. If omitted, uses robust 99th percentile."
    )

    ap.add_argument(
        "--smooth_genes",
        type=int,
        default=50,
        help="Moving-average window across genome-ordered genes."
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed."
    )

    args = ap.parse_args()

    expr_a, meta_a = load_sample_expr(
        args.genes_txt,
        args.mtx_a,
        args.cells_order_a,
        args.pred_a,
        "PDAC_A"
    )

    expr_b, meta_b = load_sample_expr(
        args.genes_txt,
        args.mtx_b,
        args.cells_order_b,
        args.pred_b,
        "PDAC_B"
    )

    expr = pd.concat([expr_a, expr_b], axis=1, join="inner")
    meta = pd.concat([meta_a, meta_b], axis=0, ignore_index=True)

    meta = meta[meta["cell_name"].isin(expr.columns)].copy()

    meta = order_cells(meta, seed=args.seed)
    expr = expr.loc[:, meta["cell_name"].tolist()]

    genes = expr.index.astype(str).tolist()
    coords = get_gene_coords(genes, args.cache)

    coords = coords.rename(columns={"external_gene_name": "gene"})
    coords = coords.set_index("gene")

    keep_genes = [g for g in genes if g in coords.index]

    if len(keep_genes) == 0:
        raise ValueError("No genes could be mapped to coordinates.")

    tmp = coords.loc[keep_genes, ["chromosome_name", "start_position"]].copy()
    tmp["chr_key"] = tmp["chromosome_name"].map(lambda x: chr_sort_key(x)[0])
    tmp = tmp.sort_values(["chr_key", "start_position"])

    ordered_genes = tmp.index.astype(str).tolist()
    chr_vec = tmp["chromosome_name"].astype(str).tolist()

    expr = expr.loc[ordered_genes]

    disp = expr.copy()

    if not args.no_center:
        eprint("[INFO] gene-centering expression across all plotted cells")
        disp = disp.sub(disp.mean(axis=1), axis=0)

    if args.smooth_genes and args.smooth_genes > 1:
        eprint(f"[INFO] smoothing across genes with {args.smooth_genes}-gene moving average")
        disp = smooth_genes_moving_average(disp, window=args.smooth_genes)

    mat = disp.T.values.astype(np.float32)

    clip_val = args.clip if args.clip is not None else robust_clip(mat, q=99.0)
    mat = np.clip(mat, -clip_val, clip_val)

    centers, labels, boundaries = compute_chr_blocks(chr_vec)

    group_colors = {
        ("PDAC_A", "Tumor"): "#d95f02",
        ("PDAC_B", "Tumor"): "#7570b3",
        ("PDAC_A", "Normal"): "#1b9e77",
        ("PDAC_B", "Normal"): "#66a61e",
    }

    group_order = {
        ("PDAC_A", "Tumor"): 0,
        ("PDAC_B", "Tumor"): 1,
        ("PDAC_A", "Normal"): 2,
        ("PDAC_B", "Normal"): 3,
    }

    group_code = meta.apply(
        lambda r: group_order[(r["sample"], r["label"])],
        axis=1
    ).values[:, None]

    group_cmap = ListedColormap([
        group_colors[("PDAC_A", "Tumor")],
        group_colors[("PDAC_B", "Tumor")],
        group_colors[("PDAC_A", "Normal")],
        group_colors[("PDAC_B", "Normal")],
    ])

    fig = plt.figure(figsize=(16, 4.5))

    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[0.018, 0.93],
        wspace=0.02
    )

    ax_strip = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1])

    ax_strip.imshow(
        group_code,
        aspect="auto",
        interpolation="nearest",
        cmap=group_cmap
    )

    ax_strip.set_xticks([])
    ax_strip.set_yticks([])

    for s in ax_strip.spines.values():
        s.set_visible(True)

    norm = TwoSlopeNorm(vmin=-clip_val, vcenter=0.0, vmax=clip_val)

    im = ax.imshow(
        mat,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=norm
    )

    for b in boundaries[:-1]:
        ax.axvline(b, color="black", linewidth=0.8, alpha=0.8)

    block_boundaries = []
    prev = None

    for i, row in meta.iterrows():
        cur = (row["sample"], row["label"])

        if prev is not None and cur != prev:
            block_boundaries.append((i - 0.5, prev, cur))

        prev = cur

    for y, prev_blk, cur_blk in block_boundaries:
        lw = 1.5 if prev_blk[1] != cur_blk[1] else 0.8
        ax.axhline(y, color="black", linewidth=lw)

    ax.set_xticks(centers)
    ax.set_xticklabels(labels, fontsize=12)
    ax.tick_params(axis="x", length=0)

    ax.set_xlabel("Chromosome", fontsize=18)
    ax.set_yticks([])
    ax.set_ylabel("")
    ax.set_title(args.title, fontsize=22, pad=12, weight="bold")

    # Small colorbar at bottom-right, similar to reference figure
    cax = ax.inset_axes([1.025, 0.065, 0.018, 0.16])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=10)

    handles = [
        Patch(facecolor=group_colors[("PDAC_A", "Tumor")], edgecolor="none", label="PDAC_A T"),
        Patch(facecolor=group_colors[("PDAC_B", "Tumor")], edgecolor="none", label="PDAC_B T"),
        Patch(facecolor=group_colors[("PDAC_A", "Normal")], edgecolor="none", label="PDAC_A N"),
        Patch(facecolor=group_colors[("PDAC_B", "Normal")], edgecolor="none", label="PDAC_B N"),
    ]

    fig.legend(
        handles=handles,
        title="Group",
        loc="center left",
        bbox_to_anchor=(0.025, 0.50),
        frameon=False,
        fontsize=12,
        title_fontsize=14,
        handlelength=1.0,
        handleheight=1.0,
    )

    fig.subplots_adjust(left=0.12, right=0.90, top=0.90, bottom=0.11)

    fig.savefig(args.out_png, dpi=args.dpi, bbox_inches="tight")
    eprint(f"[OK] wrote {args.out_png}")


if __name__ == "__main__":
    main()