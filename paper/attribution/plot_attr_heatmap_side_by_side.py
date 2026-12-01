from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_heat(corr_tsv: str, union_genes_txt: str) -> pd.DataFrame:
    corr = pd.read_csv(corr_tsv, sep="\t", index_col=0)

    with open(union_genes_txt, "r") as f:
        genes = [x.strip() for x in f if x.strip()]

    missing = [g for g in genes if g not in corr.index]
    if missing:
        raise ValueError(
            f"{len(missing)} union genes not found in correlation matrix. Example: {missing[:10]}"
        )

    heat = corr.loc[genes].copy()
    row_order = heat.abs().max(axis=1).sort_values(ascending=False).index
    heat = heat.loc[row_order]
    return heat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr_tsv_a", required=True)
    ap.add_argument("--union_genes_a", required=True)
    ap.add_argument("--label_a", default="Moncada et al. PDAC_A")

    ap.add_argument("--corr_tsv_b", required=True)
    ap.add_argument("--union_genes_b", required=True)
    ap.add_argument("--label_b", default="Moncada et al. PDAC_B")

    ap.add_argument("--out_png", required=True)

    ap.add_argument("--fig_w_per_panel", type=float, default=6.4)
    ap.add_argument("--fig_h_per_gene", type=float, default=0.18)
    ap.add_argument("--fontsize", type=float, default=7.0)
    ap.add_argument("--panel_label_fontsize", type=float, default=15.0)
    ap.add_argument("--suptitle_fontsize", type=float, default=18.0)
    ap.add_argument("--suptitle", default="Moncada et al.: Gene–Embedding Correlation Heatmaps")

    args = ap.parse_args()

    heat_a = load_heat(args.corr_tsv_a, args.union_genes_a)
    heat_b = load_heat(args.corr_tsv_b, args.union_genes_b)

    n_rows = max(len(heat_a), len(heat_b))
    fig_h = max(4.5, n_rows * args.fig_h_per_gene)
    fig_w = args.fig_w_per_panel * 2 + 0.5

    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h))
    fig.subplots_adjust(
    left=0.07,
    right=0.93,
    top=0.955,
    bottom=0.06,
    wspace=0.18
    )

    im1 = axes[0].imshow(
        heat_a.values,
        aspect="auto",
        cmap="bwr",
        vmin=-1.0,
        vmax=1.0,
        interpolation="nearest"
    )
    axes[0].set_xticks(range(heat_a.shape[1]))
    axes[0].set_xticklabels(heat_a.columns, rotation=45, ha="right", fontsize=args.fontsize)
    axes[0].set_yticks(range(heat_a.shape[0]))
    axes[0].set_yticklabels(heat_a.index, fontsize=args.fontsize)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
    axes[0].text(
        0.5, -0.045, args.label_a,
        transform=axes[0].transAxes,
        ha="center", va="top",
        fontsize=args.panel_label_fontsize
    )

    im2 = axes[1].imshow(
        heat_b.values,
        aspect="auto",
        cmap="bwr",
        vmin=-1.0,
        vmax=1.0,
        interpolation="nearest"
    )
    axes[1].set_xticks(range(heat_b.shape[1]))
    axes[1].set_xticklabels(heat_b.columns, rotation=45, ha="right", fontsize=args.fontsize)
    axes[1].set_yticks(range(heat_b.shape[0]))
    axes[1].set_yticklabels(heat_b.index, fontsize=args.fontsize)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    axes[1].text(
        0.5, -0.045, args.label_b,
        transform=axes[1].transAxes,
        ha="center", va="top",
        fontsize=args.panel_label_fontsize
    )

    cbar = fig.colorbar(im2, ax=axes, fraction=0.014, pad=0.01)
    cbar.set_label("Pearson correlation", fontsize=args.fontsize + 1)
    cbar.ax.tick_params(labelsize=args.fontsize + 1)

    fig.suptitle(args.suptitle, fontsize=args.suptitle_fontsize, y=0.985)

    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] wrote {out_png}")
    print(f"[INFO] PDAC_A heatmap shape = {heat_a.shape}")
    print(f"[INFO] PDAC_B heatmap shape = {heat_b.shape}")


if __name__ == "__main__":
    main()