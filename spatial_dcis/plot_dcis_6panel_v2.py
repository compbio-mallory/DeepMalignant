#!/usr/bin/env python3
"""DCIS1/DCIS2 six-panel figure (A-F) from v2 DeepMalignant calls + the other tools' predictions.

Follows plot_spatial_6panel_direct.py: one shared frame computed from all tissue spots
(target_ratio 1.80, pad 0.03), equal aspect, y inverted via set_ylim, no ticks/spines,
normal drawn first (alpha 0.75) then tumor (alpha 0.90), rasterized dots, tab:blue / tab:orange.

Panels: A DeepMalignant (v2, CNA-weighted edges); B DeepMalignant with constant edge weights;
        C CopyKAT; D scMalignantFinder; E Cancer-Finder; F PreCanCell.
G and H are added separately in Illustrator.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
REV = ROOT / "gr_revision1"
ACCRE = Path("/gpfs/research/fangroup/pb25e/from_ACCRE")
TAG = "autocall2_centerNone_v1"

NORMAL_COLOR = "#1f77b4"  # Matplotlib tab:blue
TUMOR_COLOR = "#ff7f0e"   # Matplotlib tab:orange


def check_columns(df: pd.DataFrame, required: list, source: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {source}: {missing}")


def load_spatial(spatial_dir: Path) -> pd.DataFrame:
    modern = spatial_dir / "tissue_positions.csv"
    legacy = spatial_dir / "tissue_positions_list.csv"
    if modern.is_file():
        df = pd.read_csv(modern)
    elif legacy.is_file():
        head = legacy.open().readline()
        df = pd.read_csv(legacy) if ("barcode" in head or "in_tissue" in head) else pd.read_csv(
            legacy, header=None,
            names=["barcode", "in_tissue", "array_row", "array_col",
                   "pxl_row_in_fullres", "pxl_col_in_fullres"])
    else:
        raise FileNotFoundError(f"No tissue_positions file under {spatial_dir}")
    df = df.rename(columns={"barcode": "cell_name",
                            "pxl_row_in_fullres": "pxl_row",
                            "pxl_col_in_fullres": "pxl_col"})
    required = ["cell_name", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
    check_columns(df, required, str(spatial_dir))
    df = df[required].copy()
    df["cell_name"] = df["cell_name"].astype(str)
    return df


def load_ours(per_cell_path: Path, cluster_path: Path) -> pd.DataFrame:
    cells = pd.read_csv(per_cell_path, sep="\t")
    check_columns(cells, ["cell_name", "cluster"], str(per_cell_path))
    tumor_clusters = set(pd.read_csv(cluster_path, header=None).iloc[:, 0].astype(int))
    out = cells[["cell_name", "cluster"]].copy()
    out["tumor_call"] = out["cluster"].isin(tumor_clusters)
    return out[["cell_name", "tumor_call"]]


def load_copykat(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+").rename(columns={
        "cell.names": "cell_name", "copykat.pred": "copykat_pred"})
    check_columns(df, ["cell_name", "copykat_pred"], str(path))
    # Only aneuploid is tumor; diploid and any other label are non-tumor.
    df["tumor_call"] = df["copykat_pred"].astype("string").str.strip().str.lower().eq("aneuploid")
    return df[["cell_name", "tumor_call"]]


def load_scmf(path: Path) -> pd.DataFrame:
    adata = ad.read_h5ad(path, backed="r")
    try:
        check_columns(adata.obs, ["scMalignantFinder_prediction"], str(path))
        out = pd.DataFrame({
            "cell_name": list(map(str, adata.obs_names)),
            "tumor_call": adata.obs["scMalignantFinder_prediction"].astype("string")
                          .str.strip().str.lower().eq("malignant").to_numpy(),
        })
    finally:
        adata.file.close()
    return out


def load_cancerfinder(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    check_columns(df, ["sample", "predict"], str(path))
    values = pd.to_numeric(df["predict"], errors="coerce")
    if values.isna().any():
        raise ValueError(f"Non-numeric predict entries in {path}")
    return pd.DataFrame({"cell_name": df["sample"], "tumor_call": values >= 0.5})


def load_precancell(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", engine="python")
    check_columns(df, ["Sample", "freq_cancer", "freq_non_cancer", "pred_label"], str(path))
    labels = df["pred_label"].astype("string").str.strip().str.lower()
    return pd.DataFrame({"cell_name": df["Sample"], "tumor_call": labels.eq("cancer")})


def merge_predictions(spatial: pd.DataFrame, pred: pd.DataFrame, name: str) -> pd.DataFrame:
    pred = pred.copy()
    pred["cell_name"] = pred["cell_name"].astype(str)
    if pred["cell_name"].duplicated().any():
        raise ValueError(f"Duplicate barcodes in {name} predictions")
    joined = spatial.merge(pred, on="cell_name", how="left", validate="one_to_one")
    used = joined.loc[joined["tumor_call"].notna()].copy()
    used["tumor_call"] = used["tumor_call"].astype(bool)
    if used.empty:
        raise ValueError(f"No matched spots for {name}; check barcode formats and paths")
    return used


def spatial_limits(spatial: pd.DataFrame, target_ratio: float, padding: float):
    """One shared frame for all six panels; equal pixel scaling, y inverted once."""
    xmin, xmax = spatial["pxl_col"].min(), spatial["pxl_col"].max()
    ymin, ymax = spatial["pxl_row"].min(), spatial["pxl_row"].max()
    xspan = max(float(xmax - xmin), 1.0)
    yspan = max(float(ymax - ymin), 1.0)
    xmin -= xspan * padding
    xmax += xspan * padding
    ymin -= yspan * padding
    ymax += yspan * padding
    xspan, yspan = xmax - xmin, ymax - ymin
    if xspan / yspan < target_ratio:
        extra = (target_ratio * yspan - xspan) / 2
        xmin -= extra
        xmax += extra
    else:
        extra = (xspan / target_ratio - yspan) / 2
        ymin -= extra
        ymax += extra
    return (xmin, xmax), (ymax, ymin)


def draw_panel(ax, df, label, xlim, ylim, point_size, label_size, label_pad, hide=False):
    normal = df.loc[~df["tumor_call"]]
    tumor = df.loc[df["tumor_call"]]
    ax.scatter(normal["pxl_col"], normal["pxl_row"], s=point_size,
               c=NORMAL_COLOR, alpha=0.75, linewidths=0, rasterized=True)
    ax.scatter(tumor["pxl_col"], tumor["pxl_row"], s=point_size,
               c=TUMOR_COLOR, alpha=0.90, linewidths=0, rasterized=True)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)  # invert only here; do not also use invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if label:
        # Drawn invisibly when hidden so the tight bbox still reserves the slot
        # at the size a real letter would take; add the letters in Illustrator.
        ax.text(0.5, label_pad, label, transform=ax.transAxes, ha="center", va="top",
                fontsize=label_size, fontweight="bold", alpha=0.0 if hide else 1.0)


def build(sample: str, args) -> pd.DataFrame:
    other = ACCRE / "other_tool_results" / sample
    spatial = load_spatial(ACCRE / f"spatial-{sample}")
    if not args.all_spots_frame:
        spatial = spatial.loc[spatial["in_tissue"].astype(int) == 1].copy()
    if spatial.empty:
        raise ValueError(f"{sample}: no spatial spots after tissue filtering")

    v2 = REV / "results/dcis_rerun/v2" / sample / f"seed_{args.seed}"
    const = REV / "results/dcis_rerun/v2const" / sample / f"seed_{args.seed}"
    inputs = [
        ("A", "DeepMalignant", load_ours(v2 / f"run.{TAG}.per_cell.tsv",
                                         v2 / f"run.{TAG}.tumor_clusters.txt")),
        ("B", "DeepMalignant (constant edge)", load_ours(const / f"run.{TAG}.per_cell.tsv",
                                                         const / f"run.{TAG}.tumor_clusters.txt")),
        ("C", "CopyKAT", load_copykat(other / "prediction_aligned.txt")),
        ("D", "scMalignantFinder", load_scmf(other / f"{sample}_hg38.scMF.h5ad")),
        ("E", "Cancer-Finder", load_cancerfinder(other / f"{sample}_hg38.cancerfinder_thr0.5.csv")),
        ("F", "PreCanCell", load_precancell(other / f"{sample}_hg38.precancell.tsv")),
    ]
    panels = [(letter, method, merge_predictions(spatial, pred, f"{sample}/{method}"))
              for letter, method, pred in inputs]

    # Bounds computed once from the full tissue, keeping all six panels aligned.
    if str(args.target_ratio).lower() == "auto":
        xspan = max(float(spatial["pxl_col"].max() - spatial["pxl_col"].min()), 1.0)
        yspan = max(float(spatial["pxl_row"].max() - spatial["pxl_row"].min()), 1.0)
        ratio = xspan / yspan
    else:
        ratio = float(args.target_ratio)
    xlim, ylim = spatial_limits(spatial, ratio, args.pad_frac)

    # Size the canvas to the frame so the equal-aspect axes leave no slack in the cells.
    left, right = 0.01, 0.99
    top = 0.93 if args.legend else 0.99
    bottom = args.bottom
    ax_w = args.fig_width * (right - left) / (3 + 2 * args.wspace)
    fig_height = ax_w / ratio * (2 + args.hspace) / (top - bottom)
    fig, axes = plt.subplots(2, 3, figsize=(args.fig_width, fig_height))
    for ax, (letter, _method, df) in zip(axes.flat, panels):
        draw_panel(ax, df, letter, xlim, ylim,
                   args.point_size, args.label_size, args.label_pad,
                   hide=args.no_labels)

    if args.legend:
        handles = [
            Line2D([0], [0], marker="o", linestyle="none", markersize=8,
                   markerfacecolor=TUMOR_COLOR, markeredgecolor="none", label="malignant"),
            Line2D([0], [0], marker="o", linestyle="none", markersize=8,
                   markerfacecolor=NORMAL_COLOR, markeredgecolor="none", label="normal"),
        ]
        fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
                   fontsize=12, bbox_to_anchor=(0.5, 0.99))
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom,
                        wspace=args.wspace, hspace=args.hspace)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = outdir / f"{sample}_six_panel_v2_seed{args.seed}"
    fig.savefig(f"{stem}.png", dpi=args.dpi, bbox_inches="tight", transparent=args.transparent)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", transparent=args.transparent)
    plt.close(fig)
    print(f"Saved: {stem}.png / .pdf")

    return pd.DataFrame([{
        "sample": sample,
        "panel": letter,
        "method": method,
        "tissue_spots": len(spatial),
        "matched_spots": len(df),
        "tumor_spots": int(df["tumor_call"].sum()),
        "normal_spots": int((~df["tumor_call"]).sum()),
    } for letter, method, df in panels])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", default="DCIS1,DCIS2")
    p.add_argument("--seed", default="42")
    p.add_argument("--out", default=str(REV / "results/dcis_rerun/figures"))
    p.add_argument("--point_size", type=float, default=18.0)
    p.add_argument("--fig_width", type=float, default=18.0)
    p.add_argument("--target_ratio", default="auto",
                   help="'auto' = frame matches the tissue's own aspect; or a number")
    p.add_argument("--wspace", type=float, default=0.02)
    p.add_argument("--hspace", type=float, default=0.12)
    p.add_argument("--bottom", type=float, default=0.05)
    p.add_argument("--pad_frac", type=float, default=0.03)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--label_size", type=float, default=22.0)
    p.add_argument("--label_pad", type=float, default=-0.05,
                   help="letter position in axes coords (more negative = further below)")
    p.add_argument("--labels", dest="no_labels", action="store_false",
                   help="draw the A-F letters (off by default; add them in Illustrator)")
    p.set_defaults(no_labels=True)
    p.add_argument("--legend", action="store_true", help="draw the malignant/normal legend on top")
    p.add_argument("--transparent", action="store_true")
    p.add_argument("--all_spots_frame", action="store_true",
                   help="frame from every spot on the slide instead of in-tissue spots only")
    args = p.parse_args()
    if str(args.target_ratio).lower() != "auto" and float(args.target_ratio) <= 0:
        p.error("target_ratio must be 'auto' or a positive number")
    if not (0 <= args.pad_frac < 0.5):
        p.error("pad_frac must be in [0, 0.5)")

    summary = pd.concat([build(s, args) for s in args.samples.split(",") if s], ignore_index=True)
    out = Path(args.out) / f"six_panel_counts_seed{args.seed}.tsv"
    summary.to_csv(out, sep="\t", index=False)
    print("\n" + summary.to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
