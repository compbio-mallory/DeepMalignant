#!/usr/bin/env python
"""Revised Figure 6 for DCIS2: one row of three panels.

A  every spot deconvolved by RCTD; tumor spots outlined
B  fibroblast-to-epithelium MIF-CD74/CD44 signalling (COMMOT)
C  the tumor-normal difference under increasingly strict matching

Panel C reads the matched-test tables so the figure cannot drift from the numbers.

Run from gr_revision1/:  python scripts/dcis_rerun/dcis2_fig6_final.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Wedge
from scipy.spatial import cKDTree

RASTER = True

CTYPE_COLORS = {"B_cell": "#2ca89a", "Endothelial": "#d87bbd", "Epithelial": "#f2a33c",
                "Fibroblast": "#e8485f", "Myeloid": "#8b5bb5", "NK_cell": "#f2e215",
                "T_cell": "#4c9bd4"}
PRETTY = {"B_cell": "B cell", "Endothelial": "Endothelial", "Epithelial": "Epithelial",
          "Fibroblast": "Fibroblast", "Myeloid": "Myeloid", "NK_cell": "NK Cell",
          "T_cell": "T Cell"}
CCOLORS = {"Other": "#e3e3e3", "Epithelial_normal": "#4c9bd4",
           "Epithelial_tumor": "#f2a33c", "Fibroblast": "#e8485f"}
CORDER = ["Other", "Epithelial_normal", "Epithelial_tumor", "Fibroblast"]
SIGNAL = "MIF-CD74_CD44 from fibroblasts"


def draw_pies(ax, xy, W, ctypes, radius, outline=None):
    patches, colors = [], []
    for k in range(len(xy)):
        w = W[k]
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
                                      linewidths=0, rasterized=RASTER))
    if outline is not None and len(outline):
        ax.add_collection(PatchCollection([Wedge(q, radius, 0, 360) for q in outline],
                                          facecolors="none", edgecolors="black",
                                          linewidths=0.35, rasterized=RASTER))


def spatial_frame(ax, xy, pad, extra_bottom=0.0):
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].max() + pad + extra_bottom, xy[:, 1].min() - pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("white"); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accre", default="/gpfs/research/fangroup/pb25e/from_ACCRE")
    ap.add_argument("--annot", default="results/dcis_rerun/dcis2_celltype_annotation_v2.tsv")
    ap.add_argument("--weights",
                    default="/gpfs/research/fangroup/pb25e/from_ACCRE/spacexr_dc2/results/rctd_dcis2/rctd_weights_full.tsv")
    ap.add_argument("--four_way", default="results/dcis2_r3q7/v2_all_matched/distance_matched.tsv")
    ap.add_argument("--five_way", default="results/dcis2_r3q7/v2_supply_matched/distance_matched.tsv")
    ap.add_argument("--pair", default="MIF-CD74_CD44")
    ap.add_argument("--radius_frac", type=float, default=0.42)
    ap.add_argument("--legend_band", type=float, default=19.0)
    ap.add_argument("--arrow_min_w", type=float, default=2.6)
    ap.add_argument("--arrow_max_w", type=float, default=7.5)
    ap.add_argument("--arrow_alpha_floor", type=float, default=0.80)
    ap.add_argument("--arrow_len_min", type=float, default=1.6)
    ap.add_argument("--arrow_len_max", type=float, default=3.2)
    ap.add_argument("--out", default="results/dcis2_r3q7/fig6")
    ap.add_argument("--dpi", type=float, default=600.0)
    ap.add_argument("--vector", action="store_true",
                    help="draw the spatial panels as vector art instead of rasterizing")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global RASTER
    RASTER = not a.vector

    ad = sc.read_h5ad(os.path.join(a.accre, "pankaj/after_commot_spatial_communication.h5ad"))
    ann = pd.read_csv(a.annot, sep="\t", index_col=0)["commot_celltype"].astype(str)
    ann.index = ann.index.astype(str)
    obs = ad.obs_names.astype(str)
    graw = ann.reindex(obs).fillna("Other").to_numpy()
    g = np.where(np.isin(graw, CORDER), graw, "Other")
    is_tumor = g == "Epithelial_tumor"
    fib = np.where(g == "Fibroblast")[0]
    is_epi = np.isin(g, ["Epithelial_normal", "Epithelial_tumor"])

    xy = np.asarray(ad.obsm["spatial"], float)
    d, _ = cKDTree(xy).query(xy, k=2)
    pitch = float(np.median(d[:, 1]))
    radius = a.radius_frac * pitch
    pad, extra = 3 * radius, a.legend_band * radius

    w = pd.read_csv(a.weights, sep="\t").set_index("barcode")
    w.index = w.index.astype(str)
    ctypes = [c for c in w.columns if c in CTYPE_COLORS]
    W = np.nan_to_num(w.reindex(obs)[ctypes].to_numpy(float), nan=0.0)

    key = f"commot-CellChat-{a.pair}"
    if key not in ad.obsp:
        raise SystemExit(f"{key} not in obsp")
    S = ad.obsp[key].tocsr()
    starts, vecs, strength = [], [], []
    for i in fib:
        row = S[i]
        cols, vals = row.indices, row.data
        m = is_epi[cols] & (vals > 0)
        if not m.any():
            continue
        ww = vals[m]
        starts.append(xy[i])
        vecs.append((ww[:, None] * (xy[cols[m]] - xy[i])).sum(axis=0) / ww.sum())
        strength.append(float(ww.sum()))
    starts, vecs, strength = np.asarray(starts), np.asarray(vecs), np.asarray(strength)

    f4 = pd.read_csv(a.four_way, sep="\t").set_index("signal")
    f5 = pd.read_csv(a.five_way, sep="\t").set_index("signal")
    r4, r5 = f4.loc[SIGNAL], f5.loc[SIGNAL]
    ladder = [
        ("no matching", r4.diff_unmatched, r4.p_unmatched),
        ("distance", r4.diff_distance_matched, r4.p_distance_matched),
        ("+ composition", r4.diff_dist_purity_matched, r4.p_dist_purity_matched),
        ("+ fibroblast density", r4.diff_all_matched, r4.p_all_matched),
        ("+ fibroblast supply", r5.diff_all_matched, r5.p_all_matched),
    ]
    print(f"{len(starts)} arrows | ladder for {SIGNAL}:")
    for lab, dd, pp in ladder:
        print(f"  {lab:<22} {dd:+.5f}  p={pp:.4g}")

    plt.style.use("seaborn-v0_8")
    asp = ((xy[:, 0].max() - xy[:, 0].min() + 2 * pad)
           / (xy[:, 1].max() - xy[:, 1].min() + 2 * pad + extra))
    L, R, T, B, WS = 0.030, 0.985, 0.93, 0.14, 0.46
    ratios = [1.0, 1.0, 0.78]
    fig_w = 16.0
    units = sum(ratios) + 2 * WS * (sum(ratios) / 3.0)
    panel_w = fig_w * (R - L) / units
    fig_h = (panel_w / asp) / (T - B)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, 3, width_ratios=ratios, wspace=WS,
                          left=L, right=R, top=T, bottom=B)
    axA, axB, axC = (fig.add_subplot(gs[0, k]) for k in range(3))

    # A
    draw_pies(axA, xy, W, ctypes, radius, outline=xy[is_tumor])
    spatial_frame(axA, xy, pad, extra_bottom=extra)
    cell_hs = [Line2D([0], [0], marker="o", linestyle="none", markersize=7,
                      markerfacecolor=CTYPE_COLORS[c], markeredgecolor="none",
                      label=PRETTY[c]) for c in ctypes]
    tum = Line2D([0], [0], marker="o", linestyle="none", markersize=7,
                 markerfacecolor="none", markeredgecolor="black", markeredgewidth=0.9,
                 label="Tumor")
    blank = lambda: Line2D([0], [0], linestyle="none", marker="None", label="")
    axA.legend(handles=[tum, cell_hs[0], cell_hs[1], blank(), cell_hs[2], cell_hs[3],
                        blank(), cell_hs[4], cell_hs[5], blank(), blank(), cell_hs[6]],
               loc="lower left", bbox_to_anchor=(0.015, 0.015), frameon=False,
               fontsize=8, ncol=4, handletextpad=0.4, borderpad=0.3,
               labelspacing=0.35, columnspacing=1.0)

    # B
    for lab in CORDER:
        m = g == lab
        axB.scatter(xy[m, 0], xy[m, 1], s=7 if lab == "Other" else 10, c=CCOLORS[lab],
                    linewidths=0, rasterized=RASTER, zorder=1 if lab == "Other" else 2)
    if len(strength):
        rel = strength / strength.max()
        l0, l1 = a.arrow_len_min * pitch, a.arrow_len_max * pitch
        for p0, vv, r in zip(starts, vecs, rel):
            n = float(np.hypot(vv[0], vv[1]))
            if not np.isfinite(n) or n <= 0:
                continue
            u, ln = vv / n, l0 + r * (l1 - l0)
            wd = a.arrow_min_w + r * (a.arrow_max_w - a.arrow_min_w)
            axB.arrow(p0[0], p0[1], u[0] * ln, u[1] * ln, width=wd,
                      head_width=wd * 2.8, head_length=wd * 2.8,
                      length_includes_head=True, color="black", linewidth=0,
                      alpha=a.arrow_alpha_floor + (1 - a.arrow_alpha_floor) * r,
                      zorder=4)
    spatial_frame(axB, xy, pad, extra_bottom=extra)
    axB.legend(handles=[Line2D([0], [0], marker="o", linestyle="none", markersize=7,
                               markerfacecolor=CCOLORS[c], markeredgecolor="none",
                               label=c.replace("_", " ")) for c in CORDER],
               loc="lower left", bbox_to_anchor=(0.015, 0.015), frameon=False,
               fontsize=8, ncol=2, handletextpad=0.4, borderpad=0.3,
               labelspacing=0.35, columnspacing=1.0)

    # C
    ys = np.arange(len(ladder))[::-1]
    diffs = [t[1] * 1000.0 for t in ladder]
    axC.set_facecolor("white")
    axC.axvline(0, color="#999999", linestyle="--", linewidth=1.0, zorder=1)
    for y, (lab, dd, pp) in zip(ys, ladder):
        d3 = dd * 1000.0
        sig = pp < 0.05
        axC.plot([0, d3], [y, y], color="#cccccc", linewidth=1.2, zorder=2)
        axC.plot(d3, y, "o", markersize=9,
                 markerfacecolor="#377eb8" if sig else "white",
                 markeredgecolor="#377eb8", markeredgewidth=1.6, zorder=3)
        axC.annotate(f"p = {pp:.3g}", (d3, y), textcoords="offset points",
                     xytext=(-13, 0), ha="right", va="center", fontsize=9)
    axC.set_yticks(ys)
    axC.set_yticklabels([t[0] for t in ladder], fontsize=10)
    axC.set_ylim(-0.55, len(ladder) - 0.45)
    lo = min(diffs)
    axC.set_xlim(lo * 1.55, abs(lo) * 0.16)
    axC.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axC.tick_params(axis="x", labelsize=9)
    axC.set_xlabel("difference in received MIF signal,\n"
                   "tumor $-$ normal ($\\times 10^{-3}$)", fontsize=10)
    axC.grid(axis="x", alpha=0.30, linestyle=":", linewidth=0.8)
    axC.grid(axis="y", visible=False)
    for side in ("top", "right"):
        axC.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axC.spines[side].set_visible(True)
        axC.spines[side].set_color("#999999")
        axC.spines[side].set_linewidth(0.8)
    axC.tick_params(axis="y", length=0)

    for lab, cell in zip("ABC", [gs[0, 0], gs[0, 1], gs[0, 2]]):
        q = cell.get_position(fig)
        fig.text(max(q.x0 - 0.016, 0.004), q.y1 + 0.006, lab, fontsize=18,
                 fontweight="bold", ha="left", va="bottom")

    stem = os.path.join(a.out, "Figure6")
    fig.savefig(f"{stem}.png", dpi=a.dpi)
    fig.savefig(f"{stem}.pdf", dpi=a.dpi)
    print(f"\nSaved {stem}.png / .pdf")


if __name__ == "__main__":
    main()
