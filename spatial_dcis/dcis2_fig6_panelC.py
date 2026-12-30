#!/usr/bin/env python
"""Panel C of the revised Figure 6: fibroblast-to-epithelium C3-C3AR1 signalling.

Each spot is drawn in its cell-type color. For every fibroblast spot, the arrow is
the communication-weighted mean displacement toward the epithelial spots it signals
to, taken from the COMMOT per-pair matrix obsp['commot-CellChat-<pair>']:

    v_i = sum_j S_ij (x_j - x_i) / sum_j S_ij ,  over epithelial receivers j

so it points where that fibroblast's signal is going. Arrow opacity and width scale
with the total signal sum_j S_ij.

Run from gr_revision1/:  python scripts/dcis_rerun/dcis2_fig6_panelC.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

COLORS = {"Other": "#e3e3e3", "Epithelial_normal": "#4c9bd4",
          "Epithelial_tumor": "#f2a33c", "Fibroblast": "#e8485f"}
ORDER = ["Other", "Epithelial_normal", "Epithelial_tumor", "Fibroblast"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accre", default="/gpfs/research/fangroup/pb25e/from_ACCRE")
    ap.add_argument("--annot", default="results/dcis_rerun/dcis2_celltype_annotation_v2.tsv")
    ap.add_argument("--pair", default="C3-C3AR1")
    ap.add_argument("--arrow_scale", type=float, default=1.0)
    ap.add_argument("--min_width", type=float, default=0.6)
    ap.add_argument("--max_width", type=float, default=3.2)
    ap.add_argument("--legend_dx", type=float, default=-0.035)
    ap.add_argument("--legend_loc", default="lower left")
    ap.add_argument("--out", default="results/dcis2_r3q7/fig6")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ad = sc.read_h5ad(os.path.join(a.accre, "pankaj/after_commot_spatial_communication.h5ad"))
    ann = pd.read_csv(a.annot, sep="\t", index_col=0)["commot_celltype"].astype(str)
    ann.index = ann.index.astype(str)
    obs = ad.obs_names.astype(str)
    g = ann.reindex(obs).fillna("Other").to_numpy()
    g = np.where(np.isin(g, ORDER), g, "Other")

    xy = np.asarray(ad.obsm["spatial"], float)
    d, _ = cKDTree(xy).query(xy, k=2)
    pitch = float(np.median(d[:, 1]))

    key = f"commot-CellChat-{a.pair}"
    if key not in ad.obsp:
        avail = [k for k in ad.obsp if k.startswith("commot-")][:10]
        raise SystemExit(f"{key} not in obsp; first keys: {avail}")
    S = ad.obsp[key].tocsr()

    fib = np.where(g == "Fibroblast")[0]
    is_epi = np.isin(g, ["Epithelial_normal", "Epithelial_tumor"])

    starts, vecs, strength = [], [], []
    for i in fib:
        row = S[i]
        cols, vals = row.indices, row.data
        m = is_epi[cols] & (vals > 0)
        if not m.any():
            continue
        w = vals[m]
        disp = xy[cols[m]] - xy[i]
        starts.append(xy[i])
        vecs.append((w[:, None] * disp).sum(axis=0) / w.sum())
        strength.append(float(w.sum()))
    starts = np.asarray(starts)
    vecs = np.asarray(vecs) * a.arrow_scale
    strength = np.asarray(strength)
    print(f"{len(fib)} fibroblast spots, {len(starts)} with epithelial-directed signal")
    if len(strength):
        print(f"strength range {strength.min():.4g} to {strength.max():.4g}; "
              f"arrow length median {np.linalg.norm(vecs, axis=1).mean():.1f} px "
              f"(spot pitch {pitch:.1f} px)")

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for lab in ORDER:
        m = g == lab
        ax.scatter(xy[m, 0], xy[m, 1], s=9 if lab == "Other" else 13,
                   c=COLORS[lab], linewidths=0, rasterized=True,
                   zorder=1 if lab == "Other" else 2)

    if len(starts):
        rel = strength / strength.max()
        for p0, v, r in zip(starts, vecs, rel):
            if not np.isfinite(v).all() or np.allclose(v, 0):
                continue
            ax.arrow(p0[0], p0[1], v[0], v[1],
                     width=a.min_width + r * (a.max_width - a.min_width),
                     head_width=(a.min_width + r * (a.max_width - a.min_width)) * 3.0,
                     length_includes_head=True, color="black",
                     alpha=0.25 + 0.75 * r, linewidth=0, zorder=3)

    ax.set_xlim(xy[:, 0].min() - 3 * pitch, xy[:, 0].max() + 3 * pitch)
    ax.set_ylim(xy[:, 1].max() + 7 * pitch, xy[:, 1].min() - 3 * pitch)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    handles = [Line2D([0], [0], marker="o", linestyle="none", markersize=7,
                      markerfacecolor=COLORS[c], markeredgecolor="none", label=c)
               for c in ORDER]
    ax.legend(handles=handles, loc=a.legend_loc, bbox_to_anchor=(a.legend_dx, 0.0),
              frameon=False, fontsize=8, ncol=2, handletextpad=0.4,
              borderpad=0.5, labelspacing=0.35, columnspacing=1.1)

    stem = os.path.join(a.out, f"fig6_panelC_{a.pair.replace('-', '_')}")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    print(f"Saved {stem}.png / .pdf")


if __name__ == "__main__":
    main()
