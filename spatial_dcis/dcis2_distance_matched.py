#!/usr/bin/env python
"""DCIS2: fibroblast-derived signal and CD74, tumor vs normal epithelium, matched on distance to fibroblasts.

Signal = COMMOT matrix (published DCIS2 run) summed over fibroblast sender spots -> received per spot.
Distance bands to nearest fibroblast spot (um, lattice-calibrated). Test: stratified permutation of the
mean log1p difference (tumor - normal) within bands, weighted by band size; plus unstratified.
"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import string

import numpy as np, pandas as pd, scanpy as sc
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

BANDS = [0, 150, 250, 350, 550, 1000, np.inf]
BLAB = ["<150", "150-250", "250-350", "350-550", "550-1000", ">1000"]
COLORS = {"Tumor": "#e41a1c", "Normal": "#377eb8"}
SIGNALS = ["MIF-CD74_CD44", "C3-C3AR1"]


def perm(y, g, s, n_perm, rng):
    y = np.log1p(np.asarray(y, float)); g = np.asarray(g); s = np.asarray(s)
    blocks = [(y[s == b], g[s == b] == "Tumor") for b in np.unique(s)]
    blocks = [(yb, gb, min(gb.sum(), (~gb).sum())) for yb, gb in blocks if gb.sum() >= 3 and (~gb).sum() >= 3]
    if not blocks:
        return np.nan, np.nan, 0
    w = np.array([b[2] for b in blocks], float)
    def stat(p):
        return np.average([yb[(rng.permutation(gb) if p else gb)].mean() - yb[~(rng.permutation(gb) if p else gb)].mean()
                           if False else (lambda gg: yb[gg].mean() - yb[~gg].mean())(rng.permutation(gb) if p else gb)
                           for yb, gb, _ in blocks], weights=w)
    obs = stat(False)
    null = np.array([stat(True) for _ in range(n_perm)])
    return obs, (1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1), int(sum(len(b[0]) for b in blocks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accre", default="/gpfs/research/fangroup/pb25e/from_ACCRE")
    ap.add_argument("--annot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_perm", type=int, default=5000)
    ap.add_argument("--ligand_targets", default="results/nichenet/ligand_targets.tsv",
                    help="NicheNet prior ligand-target table; empty string disables scoring")
    ap.add_argument("--ligands", default="MIF,TGFB1,SPP1,WNT5A",
                    help="C3 and POSTN are excluded: NicheNet has no usable prior for them")
    ap.add_argument("--n_targets", type=int, default=100)
    ap.add_argument("--weights",
                    default="/gpfs/research/fangroup/pb25e/from_ACCRE/spacexr_dc2/results/rctd_dcis2/rctd_weights_full.tsv",
                    help="RCTD per-spot weights; empty string disables purity matching")
    ap.add_argument("--purity_bins", type=int, default=4)
    ap.add_argument("--near_max", type=float, default=350.0,
                    help="bands fully within this distance count as NEAR")
    ap.add_argument("--far_min", type=float, default=550.0,
                    help="bands starting at or beyond this distance count as FAR")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(1)

    ad = sc.read_h5ad(os.path.join(a.accre, "pankaj/after_commot_spatial_communication.h5ad"))
    ann = pd.read_csv(a.annot, sep="\t", index_col=0)["commot_celltype"].astype(str)
    ann.index = ann.index.astype(str)
    obs = ad.obs_names.astype(str)
    g = ann.reindex(obs)
    fib = np.where(g == "Fibroblast")[0]
    epi = np.where(g.isin(["Epithelial_tumor", "Epithelial_normal"]))[0]
    grp = np.where(g.iloc[epi] == "Epithelial_tumor", "Tumor", "Normal")
    px = np.asarray(ad.obsm["spatial"], float)
    d, _ = cKDTree(px).query(px, k=2)
    um = 100.0 / np.median(d[:, 1])
    xy = px * um
    dist, _ = cKDTree(xy[fib]).query(xy[epi], k=1)
    band = pd.cut(dist, BANDS, labels=BLAB, right=False).astype(str)
    print(f"{len(obs)} spots; {um:.3f} um/px; fibroblast {len(fib)}, tumor {int((grp=='Tumor').sum())}, normal {int((grp=='Normal').sum())}")
    print("spots per distance band (tumor / normal):")
    print(pd.crosstab(band, grp).reindex(BLAB).fillna(0).astype(int).to_string())

    # Epithelial purity. Normal spots carry far more fibroblast and immune
    # content than tumor spots, and receptor genes such as CD74 are expressed by
    # those cells, so a spot-level difference can be composition rather than
    # epithelial biology. Stratify on purity as well as distance.
    strat2 = band.copy()
    if a.weights:
        wdf = pd.read_csv(a.weights, sep="\t").set_index("barcode")
        wdf.index = wdf.index.astype(str)
        pur = wdf["Epithelial"].reindex(obs[epi]).to_numpy(float)
        print(f"epithelial purity: tumor {np.nanmean(pur[grp=='Tumor']):.3f}, "
              f"normal {np.nanmean(pur[grp=='Normal']):.3f}, "
              f"{int(np.isnan(pur).sum())} spots without weights")
        q = pd.qcut(pd.Series(pur), a.purity_bins, labels=False, duplicates="drop")
        q = q.fillna(-1).astype(int).astype(str).to_numpy()
        strat2 = np.array([f"{b}|P{x}" for b, x in zip(band, q)])
        keep = pd.crosstab(strat2, grp)
        usable = ((keep >= 3).all(axis=1)).sum() if keep.shape[1] == 2 else 0
        print(f"joint strata: {len(set(strat2))} total, {usable} with >=3 spots in both groups")

        # Distance to the NEAREST fibroblast does not equalise how MANY fibroblasts
        # are nearby, and that is the ligand supply. Match on local density too.
        dens = np.array([len(cKDTree(xy[fib]).query_ball_point(q, 200.0)) for q in xy[epi]], float)
        dbin = pd.cut(dens, [-0.5, 0.5, 1.5, 2.5, np.inf],
                      labels=["d0", "d1", "d2", "d3+"]).astype(str)
        strat3 = np.array([f"{b}|{x}" for b, x in zip(dbin, q)])
        print(f"fibroblast density within 200 um: tumor mean {dens[grp=='Tumor'].mean():.3f}, "
              f"normal {dens[grp=='Normal'].mean():.3f}")
        print(pd.crosstab(dbin, grp).to_string())

        # Distance and density together, coarsened so the strata stay populated.
        cband = pd.cut(dist, [0, 350, 550, np.inf],
                       labels=["near", "mid", "far"], right=False).astype(str)
        dbin2 = np.where(dens > 0, "dpos", "d0")
        qt = pd.qcut(pd.Series(pur), 3, labels=False, duplicates="drop")
        qt = qt.fillna(-1).astype(int).astype(str).to_numpy()
        # COMMOT integrates senders out to ~2070 um here, so also match on a
        # supply index at that scale: fibroblasts weighted by 1/(1+distance).
        ftree = cKDTree(xy[fib] * um)
        supply = np.array([float(np.sum(1.0 / (1.0 + ftree.query(q, k=len(fib))[0])))
                           for q in xy[epi] * um])
        sq = pd.qcut(pd.Series(supply), 4, labels=False, duplicates="drop")
        sq = sq.fillna(-1).astype(int).astype(str).to_numpy()
        print(f"supply index: tumor {supply[grp=='Tumor'].mean():.3f}, "
              f"normal {supply[grp=='Normal'].mean():.3f}")
        strat4 = np.array([f"{c}|{d}|{t}|S{x}" for c, d, t, x in zip(cband, dbin2, qt, sq)])
        kp = pd.crosstab(strat4, grp)
        us4 = ((kp >= 3).all(axis=1)).sum() if kp.shape[1] == 2 else 0
        print(f"distance x density x purity strata: {len(set(strat4))} total, "
              f"{us4} with >=3 spots in both groups")

    vals = {}
    for s in SIGNALS:
        M = ad.obsp[f"commot-CellChat-{s}"].tocsr()
        vals[f"{s} from fibroblasts"] = np.asarray(M[fib].sum(axis=0)).ravel()[epi]
    raw = ad.X  # log1p-normalised in this object (uns has log1p)
    j = list(ad.var_names).index("CD74")
    col = raw[:, j]
    vals["CD74 expression"] = np.asarray(col.todense()).ravel()[epi] if hasattr(col, "todense") else np.ravel(col)[epi]

    # NicheNet functional readout: does the ligand's downstream programme respond?
    # score_genes subtracts an expression-matched control set, so the score is not
    # driven by library size or by how many of the targets are detected.
    if a.ligand_targets:
        lt = pd.read_csv(a.ligand_targets, sep="\t")
        for lg in [x for x in a.ligands.split(",") if x]:
            sub = lt[lt.ligand == lg].nsmallest(a.n_targets, "rank")
            if sub.empty:
                print(f"  [warn] {lg}: not in {a.ligand_targets}; skipped")
                continue
            genes = [g for g in sub.target if g in set(ad.var_names)]
            if len(genes) < 10:
                print(f"  [warn] {lg}: only {len(genes)} targets measured; skipped")
                continue
            key = f"nnscore_{lg}"
            sc.tl.score_genes(ad, genes, score_name=key, ctrl_size=50, random_state=0)
            vals[f"{lg} target score"] = np.asarray(ad.obs[key], float)[epi]
            print(f"  {lg}: {len(genes)}/{len(sub)} prior targets measured in this section")

    rows = []
    for name, v in vals.items():
        e_u, p_u, _ = perm(v, grp, np.zeros(len(v)), a.n_perm, rng)
        e_m, p_m, n_m = perm(v, grp, band, a.n_perm, rng)
        e_p, p_p, n_p = perm(v, grp, strat2, a.n_perm, rng)
        e_d, p_d, n_d = perm(v, grp, strat3, a.n_perm, rng)
        e_a, p_a, n_a = perm(v, grp, strat4, a.n_perm, rng)
        mt, mn = v[grp == "Tumor"].mean(), v[grp == "Normal"].mean()
        rows.append([name, mt, mn, e_u, p_u, e_m, p_m, n_m, e_p, p_p, n_p,
                     e_d, p_d, n_d, e_a, p_a, n_a])
        for b in BLAB:
            sel = band == b
            t, n = v[sel & (grp == "Tumor")], v[sel & (grp == "Normal")]
            if len(t) >= 3 and len(n) >= 3:
                rows.append([f"  {name} [{b} um]", t.mean(), n.mean(), np.log1p(t).mean() - np.log1p(n).mean(), np.nan, np.nan, np.nan, len(t) + len(n), np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
                             np.nan, np.nan, np.nan])
    res = pd.DataFrame(rows, columns=["signal", "mean_tumor", "mean_normal", "diff_unmatched", "p_unmatched",
                                      "diff_distance_matched", "p_distance_matched", "n_in_matched_bands",
                                      "diff_dist_purity_matched", "p_dist_purity_matched",
                                      "n_in_dist_purity_strata",
                                      "diff_density_purity_matched", "p_density_purity_matched",
                                      "n_in_density_purity_strata",
                                      "diff_all_matched", "p_all_matched", "n_in_all_strata"])
    res.to_csv(os.path.join(a.out, "distance_matched.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print("\n" + res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    # ---- difference-in-differences -------------------------------------------
    # The matched test asks whether tumor < normal once distance is held fixed.
    # It cannot separate a signalling effect from a baseline difference between
    # tumor and normal epithelium, because a constant offset at every distance
    # passes it. So also ask whether the tumor-normal gap DEPENDS on distance:
    # the far bands, where almost no fibroblast signal arrives, act as an
    # internal control for baseline. Null: permute group within each fine band.
    near = [BLAB[i] for i in range(len(BLAB)) if BANDS[i + 1] <= a.near_max]
    far = [BLAB[i] for i in range(len(BLAB)) if BANDS[i] >= a.far_min]
    print(f"\nDiD  near = {near}   far = {far}")

    nn_m, ff_m = np.isin(band, near), np.isin(band, far)
    if nn_m.sum() == 0 or ff_m.sum() == 0:
        print("DiD skipped: a side is empty")
    else:
        def did(g):
            gn = v_[nn_m & (g == "Tumor")].mean() - v_[nn_m & (g == "Normal")].mean()
            gf = v_[ff_m & (g == "Tumor")].mean() - v_[ff_m & (g == "Normal")].mean()
            return gn - gf, gn, gf

        band_ix = {b: np.where(band == b)[0] for b in set(band.tolist())}
        drows = []
        for name, v_ in vals.items():
            v_ = np.asarray(v_, float)
            obs_did, gn, gf = did(grp)
            null = np.empty(a.n_perm)
            for t in range(a.n_perm):
                gp = grp.copy()
                for ix in band_ix.values():
                    gp[ix] = rng.permutation(grp[ix])
                null[t] = did(gp)[0]
            pv = (1 + np.sum(np.abs(null) >= abs(obs_did))) / (a.n_perm + 1)
            drows.append([name, gn, gf, obs_did, pv,
                          int((nn_m & (grp == "Tumor")).sum()), int((nn_m & (grp == "Normal")).sum()),
                          int((ff_m & (grp == "Tumor")).sum()), int((ff_m & (grp == "Normal")).sum())])
        did_df = pd.DataFrame(drows, columns=["signal", "gap_near", "gap_far", "did", "p_did",
                                              "n_tumor_near", "n_normal_near",
                                              "n_tumor_far", "n_normal_far"])
        did_df.to_csv(os.path.join(a.out, "difference_in_differences.tsv"), sep="\t", index=False)
        print("\n=== Difference-in-differences (gap_near - gap_far) ===")
        print(did_df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    # ---------------------------------------------------------------------------

    plt.style.use("seaborn-v0_8")
    fig = plt.figure(figsize=(max(14.5, 4.8 * len(vals)), 4.6))
    axes = fig.subplots(1, len(vals))
    keep = [b for b in BLAB if ((band == b) & (grp == "Tumor")).sum() >= 3 and ((band == b) & (grp == "Normal")).sum() >= 3]
    for k, (name, v) in enumerate(vals.items()):
        ax = axes[k]
        for i, b in enumerate(keep):
            for off, gname in [(-0.18, "Tumor"), (0.18, "Normal")]:
                bp = ax.boxplot([v[(band == b) & (grp == gname)]], positions=[i + off], sym="", widths=0.3, whis=(0, 100))
                for o in bp["boxes"]: o.set(color=COLORS[gname], linewidth=1.2)
                for o in bp["whiskers"] + bp["caps"]: o.set(color=COLORS[gname], linewidth=1.0)
                for o in bp["medians"]: o.set(color="black", linewidth=1.2)
        ax.set_xticks(range(len(keep)))
        # rotate: six band labels do not fit side by side in a third of the figure
        ax.set_xticklabels(keep, fontsize=8.5, rotation=30, ha="right",
                           rotation_mode="anchor")
        ax.set_xlabel("distance to nearest fibroblast (µm)", fontsize=10)
        ax.grid(axis="y", alpha=0.25, linestyle=":", linewidth=0.8); ax.grid(axis="x", visible=False)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        p = res.loc[res.signal == name, "p_distance_matched"].iloc[0]
        st = "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        ax.text(0.5, -0.45, f"({string.ascii_lowercase[k]}) {name}  [matched {st}]", transform=ax.transAxes, ha="center", va="top", fontsize=11)
    fig.legend([Line2D([0], [0], color=COLORS[c], lw=6) for c in COLORS], ["Tumor epithelial spots", "Normal epithelial spots"],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=11)
    fig.tight_layout(rect=[0.01, 0.05, 0.99, 0.93])
    fig.savefig(os.path.join(a.out, "distance_matched.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(a.out, "distance_matched.pdf"), bbox_inches="tight")
    print(f"\nOutputs in {a.out}/")


if __name__ == "__main__":
    main()
