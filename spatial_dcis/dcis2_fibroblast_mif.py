#!/usr/bin/env python
"""Do fibroblasts near tumor express less MIF than fibroblasts near normal epithelium?

The matched analysis shows fibroblast MIF signalling reaches normal epithelium more
than tumor epithelium even with distance, fibroblast density and spot composition
held fixed. One candidate explanation is on the sender side: the fibroblasts
themselves may differ by neighbourhood.

Each fibroblast spot is classified two ways:
  nearest  - by the group of its single nearest epithelial spot
  majority - by the majority of epithelial spots within --radius um

Compared with Mann-Whitney, and again with the labels permuted within quartiles of
the RCTD fibroblast weight, since a spot's expression scales with how much
fibroblast it actually contains.

Run from gr_revision1/:  python scripts/dcis_rerun/dcis2_fibroblast_mif.py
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
from scipy.stats import mannwhitneyu

COL = {"near tumor": "#e41a1c", "near normal": "#377eb8"}


def stars(p):
    if np.isnan(p):
        return "n.s."
    return "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def perm_strat(v, lab, strat, n_perm, rng):
    def stat(g):
        ds, ws = [], []
        for s in np.unique(strat):
            m = strat == s
            x, y = v[m & (g == "near tumor")], v[m & (g == "near normal")]
            if len(x) >= 3 and len(y) >= 3:
                ds.append(x.mean() - y.mean())
                ws.append(len(x) + len(y))
        return float(np.average(ds, weights=ws)) if ds else np.nan
    obs = stat(lab)
    if np.isnan(obs):
        return obs, np.nan
    idx = {s: np.where(strat == s)[0] for s in np.unique(strat)}
    hits = 0
    for _ in range(n_perm):
        g = lab.copy()
        for ix in idx.values():
            g[ix] = rng.permutation(lab[ix])
        if abs(stat(g)) >= abs(obs):
            hits += 1
    return obs, (1 + hits) / (n_perm + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accre", default="/gpfs/research/fangroup/pb25e/from_ACCRE")
    ap.add_argument("--annot", default="results/dcis_rerun/dcis2_celltype_annotation_v2.tsv")
    ap.add_argument("--weights",
                    default="/gpfs/research/fangroup/pb25e/from_ACCRE/spacexr_dc2/results/rctd_dcis2/rctd_weights_full.tsv")
    ap.add_argument("--genes", default="MIF,C3")
    ap.add_argument("--radius", type=float, default=300.0)
    ap.add_argument("--n_perm", type=int, default=5000)
    ap.add_argument("--out", default="results/dcis2_r3q7/fibroblast_sender")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(1)

    ad = sc.read_h5ad(os.path.join(a.accre, "pankaj/after_commot_spatial_communication.h5ad"))
    ann = pd.read_csv(a.annot, sep="\t", index_col=0)["commot_celltype"].astype(str)
    ann.index = ann.index.astype(str)
    obs = ad.obs_names.astype(str)
    g = ann.reindex(obs).fillna("Other").to_numpy()
    fib = np.where(g == "Fibroblast")[0]
    epi = np.where(np.isin(g, ["Epithelial_tumor", "Epithelial_normal"]))[0]
    epi_is_tumor = g[epi] == "Epithelial_tumor"

    xy = np.asarray(ad.obsm["spatial"], float)
    d, _ = cKDTree(xy).query(xy, k=2)
    um = 100.0 / np.median(d[:, 1])
    xyu = xy * um

    etree = cKDTree(xyu[epi])
    dist_near, idx_near = etree.query(xyu[fib], k=1)
    lab_nearest = np.where(epi_is_tumor[idx_near], "near tumor", "near normal")

    lab_major, n_drop = [], 0
    for q in xyu[fib]:
        ii = etree.query_ball_point(q, a.radius)
        if len(ii) == 0:
            lab_major.append("none")
            n_drop += 1
            continue
        frac = epi_is_tumor[np.asarray(ii)].mean()
        lab_major.append("near tumor" if frac > 0.5 else "near normal")
    lab_major = np.asarray(lab_major)

    w = pd.read_csv(a.weights, sep="\t").set_index("barcode")
    w.index = w.index.astype(str)
    fw = w["Fibroblast"].reindex(obs[fib]).to_numpy(float)
    q4 = pd.qcut(pd.Series(fw), 4, labels=False, duplicates="drop")
    q4 = q4.fillna(-1).astype(int).astype(str).to_numpy()

    print(f"{len(fib)} fibroblast spots; {um:.3f} um/px")
    for nm, lab in [("nearest", lab_nearest), ("majority", lab_major)]:
        vals, cnts = np.unique(lab, return_counts=True)
        print(f"  {nm}: " + ", ".join(f"{v} {c}" for v, c in zip(vals, cnts)))
    print(f"  median distance to that nearest epithelial spot: {np.median(dist_near):.0f} um")
    print(f"  fibroblast weight: near tumor {fw[lab_nearest=='near tumor'].mean():.3f}, "
          f"near normal {fw[lab_nearest=='near normal'].mean():.3f}")

    genes = [x for x in a.genes.split(",") if x]
    rows = []
    for gene in genes:
        if gene not in ad.var_names:
            print(f"[warn] {gene} not measured")
            continue
        j = list(ad.var_names).index(gene)
        col = ad.X[:, j]
        v = (np.asarray(col.todense()).ravel() if hasattr(col, "todense") else np.ravel(col))[fib].astype(float)
        print(f"\n=== {gene} in fibroblast spots ===")
        for nm, lab in [("nearest", lab_nearest), ("majority", lab_major)]:
            keep = lab != "none"
            vv, ll, qq = v[keep], lab[keep], q4[keep]
            t, n = vv[ll == "near tumor"], vv[ll == "near normal"]
            if len(t) < 3 or len(n) < 3:
                print(f"  {nm}: too few spots (tumor {len(t)}, normal {len(n)})")
                continue
            p = mannwhitneyu(t, n, alternative="two-sided").pvalue
            diff, p_m = perm_strat(vv, ll, qq, a.n_perm, rng)
            print(f"  {nm}: near tumor {t.mean():.4f} (n={len(t)}), "
                  f"near normal {n.mean():.4f} (n={len(n)}), diff {t.mean()-n.mean():+.4f}")
            print(f"      Mann-Whitney p={p:.4g} | fibroblast-weight-matched diff {diff:+.4f}, p={p_m:.4g}")
            rows.append([gene, nm, len(t), len(n), t.mean(), n.mean(),
                         t.mean() - n.mean(), p, diff, p_m])

    if rows:
        df = pd.DataFrame(rows, columns=["gene", "neighbourhood", "n_near_tumor", "n_near_normal",
                                         "mean_near_tumor", "mean_near_normal", "diff",
                                         "p_mannwhitney", "diff_weight_matched", "p_weight_matched"])
        df.to_csv(os.path.join(a.out, "fibroblast_ligand_by_neighbour.tsv"), sep="\t", index=False)

        plt.style.use("seaborn-v0_8")
        fig, axes = plt.subplots(1, len(genes), figsize=(4.6 * len(genes), 4.2), squeeze=False)
        for k, gene in enumerate(genes):
            ax = axes[0][k]
            j = list(ad.var_names).index(gene)
            col = ad.X[:, j]
            v = (np.asarray(col.todense()).ravel() if hasattr(col, "todense") else np.ravel(col))[fib].astype(float)
            arrs = [v[lab_nearest == "near tumor"], v[lab_nearest == "near normal"]]
            for i, (lab, arr) in enumerate(zip(["near tumor", "near normal"], arrs)):
                bp = ax.boxplot([arr], positions=[i], widths=0.42, sym="", whis=(0, 100))
                for o in bp["boxes"]:
                    o.set(color=COL[lab], linewidth=1.2)
                for o in bp["whiskers"] + bp["caps"]:
                    o.set(color=COL[lab], linewidth=1.0)
                for o in bp["medians"]:
                    o.set(color="black", linewidth=1.2)
            ax.set_xticks([0, 1])
            ax.set_xticklabels([f"near tumor\n(n={len(arrs[0])})", f"near normal\n(n={len(arrs[1])})"])
            ax.set_ylabel(f"{gene} in fibroblast spots\n(log-normalized)", fontsize=9.5)
            r = df[(df.gene == gene) & (df.neighbourhood == "nearest")]
            if len(r):
                hi = max(arrs[0].max(), arrs[1].max())
                ax.set_ylim(0, hi * 1.08)
                ax.text(0.5, 1.03, stars(float(r.p_mannwhitney.iloc[0])), transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=13, clip_on=False)
            ax.set_xlim(-0.6, 1.6)
            ax.grid(axis="y", alpha=0.25, linestyle=":", linewidth=0.8)
            ax.grid(axis="x", visible=False)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        fig.legend([Line2D([0], [0], color=COL[c], lw=6) for c in COL],
                   ["fibroblasts near tumor", "fibroblasts near normal"],
                   loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=10)
        fig.subplots_adjust(left=0.13, right=0.98, top=0.82, bottom=0.17, wspace=0.34)
        stem = os.path.join(a.out, "fibroblast_ligand")
        fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{stem}.pdf", bbox_inches="tight")
        print(f"\nSaved {stem}.png / .pdf and the table")


if __name__ == "__main__":
    main()
