#!/usr/bin/env python
"""Panels A and B of the revised Figure 6: RCTD composition of DCIS2 spots.

A  normal spots as pie charts; tumor spots as black crossed circles
B  every spot as a pie chart, tumor spots included

The matched scRNA reference has no malignant class, so in B the tumor spots are
decomposed into the normal reference cell types; their high epithelial weight is
a consequence of that, not a claim about their composition. Tumor pies carry a
black outline so they stay identifiable (--no_outline to drop it).

Run from gr_revision1/:  python scripts/dcis_rerun/dcis2_fig6_pies.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge
from scipy.spatial import cKDTree

# Matched by eye to the current Figure 6 legend -- edit if you have the exact hex.
CTYPE_COLORS = {
    "B_cell":      "#2ca89a",
    "Endothelial": "#d87bbd",
    "Epithelial":  "#f2a33c",
    "Fibroblast":  "#e8485f",
    "Myeloid":     "#8b5bb5",
    "NK_cell":     "#f2e215",
    "T_cell":      "#4c9bd4",
}
PRETTY = {"B_cell": "B cell", "Endothelial": "Endothelial", "Epithelial": "Epithelial",
          "Fibroblast": "Fibroblast", "Myeloid": "Myeloid", "NK_cell": "NK Cell",
          "T_cell": "T Cell"}


def pies(ax, xy, weights, ctypes, radius, outline=None):
    patches, colors = [], []
    for k in range(len(xy)):
        w = weights[k]
        tot = w.sum()
        if tot <= 0:
            continue
        start = 90.0
        for c, frac in zip(ctypes, w / tot):
            if frac <= 0:
                continue
            ext = 360.0 * frac
            patches.append(Wedge(xy[k], radius, start - ext, start))
            colors.append(CTYPE_COLORS.get(c, "#999999"))
            start -= ext
    ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors="none",
                                      linewidths=0, rasterized=True))
    if outline is not None and len(outline):
        ax.add_collection(PatchCollection(
            [Wedge(p, radius, 0, 360) for p in outline], facecolors="none",
            edgecolors="black", linewidths=0.35, rasterized=True))


def crossed_circles(ax, xy, radius, lw=0.45):
    """Tumor spots as circle-with-cross, drawn in data units so they match the pies."""
    ax.add_collection(PatchCollection([Circle(q, radius) for q in xy],
                                      facecolors="none", edgecolors="black",
                                      linewidths=lw, rasterized=True))
    o = radius * 0.7071
    segs = []
    for x, y in xy:
        segs.append([(x - o, y - o), (x + o, y + o)])
        segs.append([(x - o, y + o), (x + o, y - o)])
    ax.add_collection(LineCollection(segs, colors="black", linewidths=lw * 0.85,
                                     rasterized=True))


def frame(ax, xy, radius, extra_bottom=0.0):
    ax.set_xlim(xy[:, 0].min() - 3 * radius, xy[:, 0].max() + 3 * radius)
    # y is inverted (image coordinates), so the bottom of the panel is the max
    ax.set_ylim(xy[:, 1].max() + 3 * radius + extra_bottom,
                xy[:, 1].min() - 3 * radius)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accre", default="/gpfs/research/fangroup/pb25e/from_ACCRE")
    ap.add_argument("--annot", default="results/dcis_rerun/dcis2_celltype_annotation_v2.tsv")
    ap.add_argument("--weights",
                    default="/gpfs/research/fangroup/pb25e/from_ACCRE/spacexr_dc2/results/rctd_dcis2/rctd_weights_full.tsv")
    ap.add_argument("--radius_frac", type=float, default=0.42,
                    help="pie radius as a fraction of the spot pitch")
    ap.add_argument("--no_outline", action="store_true")
    ap.add_argument("--legend", action="store_true", help="draw the cell-type legend")
    ap.add_argument("--legend_dx", type=float, default=-0.035,
                    help="shift the legend horizontally, in axes fractions")
    ap.add_argument("--legend_dy", type=float, default=0.0)
    ap.add_argument("--legend_loc", default="lower left",
                    help="e.g. 'lower right', 'lower left'")
    ap.add_argument("--out", default="results/dcis2_r3q7/fig6")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ad = sc.read_h5ad(os.path.join(a.accre, "pankaj/after_commot_spatial_communication.h5ad"))
    ann = pd.read_csv(a.annot, sep="\t", index_col=0)["commot_celltype"].astype(str)
    ann.index = ann.index.astype(str)
    obs = ad.obs_names.astype(str)
    g = ann.reindex(obs).fillna("NA").to_numpy()
    is_tumor = g == "Epithelial_tumor"

    xy = np.asarray(ad.obsm["spatial"], float)
    d, _ = cKDTree(xy).query(xy, k=2)
    pitch = float(np.median(d[:, 1]))
    radius = a.radius_frac * pitch
    print(f"{len(obs)} spots | pitch {pitch:.1f} px | pie radius {radius:.1f} px | "
          f"{is_tumor.sum()} tumor")

    w = pd.read_csv(a.weights, sep="\t").set_index("barcode")
    w.index = w.index.astype(str)
    ctypes = [c for c in w.columns if c in CTYPE_COLORS]
    missing = [c for c in w.columns if c not in CTYPE_COLORS]
    if missing:
        print(f"[warn] no color for {missing}; drawn gray")
        ctypes = list(w.columns)
    W = w.reindex(obs)[ctypes].to_numpy(float)
    W = np.nan_to_num(W, nan=0.0)
    n_nan = int((W.sum(axis=1) <= 0).sum())
    if n_nan:
        print(f"[warn] {n_nan} spots have no RCTD weights and are not drawn")

    for panel, show_tumor_pies in [("A", False), ("B", True)]:
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        if show_tumor_pies:
            pies(ax, xy, W, ctypes, radius,
                 outline=None if a.no_outline else xy[is_tumor])
        else:
            keep = ~is_tumor
            pies(ax, xy[keep], W[keep], ctypes, radius)
            crossed_circles(ax, xy[is_tumor], radius)
        extra = 7.0 * radius if (a.legend and a.legend_loc.startswith("lower")) else 0.0
        frame(ax, xy, radius, extra_bottom=extra)
        if a.legend:
            handles = [Line2D([0], [0], marker="o", linestyle="none", markersize=8,
                              markerfacecolor=CTYPE_COLORS[c], markeredgecolor="none",
                              label=PRETTY.get(c, c)) for c in ctypes if c in CTYPE_COLORS]
            # The legend fills column-major, so a full row always lands on top.
            # A blank entry in the last column's first slot gives 3 above, 4 below.
            if len(handles) == 7:
                blank = Line2D([0], [0], linestyle="none", marker="None", label="")
                handles = handles[:6] + [blank] + handles[6:]
            ax.legend(handles=handles, loc=a.legend_loc,
                      bbox_to_anchor=(a.legend_dx, a.legend_dy),
                      frameon=False, fontsize=8, ncol=4, handletextpad=0.4,
                      borderpad=0.5, labelspacing=0.35, columnspacing=1.1)
        stem = os.path.join(a.out, f"fig6_panel{panel}")
        fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {stem}.png / .pdf")


if __name__ == "__main__":
    main()
