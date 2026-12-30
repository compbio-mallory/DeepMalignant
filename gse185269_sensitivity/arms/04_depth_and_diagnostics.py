#!/usr/bin/env python3
"""Depth analysis + per-cell burden baselines + CNA-only 'normal cluster' diagnostic, on v2 seed-42 clusters."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import scipy.io
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, precision_recall_curve
sys.path.insert(0, str(Path(__file__).parent))
from common_v2 import BASE, V2, ARMS, NORMAL, GROUPS, load_run, find_config, call_clusters, metrics

out = {}
jt, jt_tumor = load_run(V2 / "seed_42/run")
cfg = find_config(jt["cluster"].to_numpy(), jt["cna_burden"].to_numpy(), jt_tumor)
print("Tied-GMM setting reproducing the caller:", cfg)
base = metrics(jt["Clone_type"], jt["cluster"].isin(jt_tumor).astype(int))
print("Joint v2 seed 42 baseline:", {k: round(v, 4) for k, v in base.items()})
assert abs(base["f1"] - 0.9235) < 1e-3

# ---- detected genes per cell from the raw RNA matrix
names = jt["cell_name"].tolist()
cells_raw = pd.read_csv(BASE / "inputs/GSE185269_Cells.csv", header=None, dtype=str)
col = max(cells_raw.columns, key=lambda c: cells_raw[c].isin(names).sum())
cl = cells_raw[col].tolist()
if cl[0] not in set(names) and cells_raw[col].iloc[1:].isin(names).sum() == cells_raw[col].isin(names).sum():
    cl = cl[1:]                                   # header row
M = scipy.io.mmread(str(BASE / "inputs/GSE185269_RNA.mtx")).tocsr()
if M.shape[1] == len(cl):
    ng = np.asarray((M > 0).sum(axis=0)).ravel()
elif M.shape[0] == len(cl):
    ng = np.asarray((M > 0).sum(axis=1)).ravel()
else:
    raise SystemExit(f"RNA.mtx shape {M.shape} matches neither orientation of {len(cl)} cells")
ngs = pd.Series(ng, index=cl)
jt["n_genes"] = ngs.reindex(jt["cell_name"]).to_numpy()
assert jt["n_genes"].notna().all()
jt["logn"] = np.log(jt["n_genes"].astype(float))
b = jt["cna_burden"].to_numpy(); ct = jt["Clone_type"]
ev = ct.isin(GROUPS).to_numpy(); y = (ct[ev] != NORMAL).astype(int).to_numpy()

med = jt[ev].groupby("Clone_type")["n_genes"].median()
print("\nMedian detected genes:", med.to_dict())
rho_n = spearmanr(b[(ct == NORMAL).to_numpy()], jt["logn"][ct == NORMAL])[0]
rho_c3 = spearmanr(b[(ct == "GBM clone 3").to_numpy()], jt["logn"][ct == "GBM clone 3"])[0]
auc_depth = roc_auc_score(y, jt["n_genes"].to_numpy()[ev])
print(f"Spearman burden~log(genes): normal {rho_n:.2f}, clone3 {rho_c3:.2f}; AUROC(detected genes) {auc_depth:.3f}")

q = pd.qcut(jt.loc[ev, "n_genes"].rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)])
rows = []
for lab in q.cat.categories:
    m = (q == lab).to_numpy()
    rows.append({"quintile": lab, "cells": int(m.sum()), "frac_tumor": y[m].mean(), "auroc": roc_auc_score(y[m], b[ev][m])})
rows.append({"quintile": "All", "cells": int(ev.sum()), "frac_tumor": y.mean(), "auroc": roc_auc_score(y, b[ev])})
qt = pd.DataFrame(rows); print("\nDepth quintiles:\n" + qt.round(3).to_string(index=False))

# per-cell burden as a classifier (label-optimised threshold, upper bound)
pr, rc, _ = precision_recall_curve(y, b[ev]); f = 2 * pr * rc / np.clip(pr + rc, 1e-12, None); i = int(np.nanargmax(f))
print(f"\nPer-cell burden: AUROC {roc_auc_score(y, b[ev]):.3f}; best F1 {f[i]:.3f} (P {pr[i]:.3f}, R {rc[i]:.3f})")


def depth_correct(df):
    x = df["logn"].to_numpy(); bb = df["cna_burden"].to_numpy(); c = df["cluster"].to_numpy()
    xd = x - pd.Series(x).groupby(c).transform("mean").to_numpy()
    bd = bb - pd.Series(bb).groupby(c).transform("mean").to_numpy()
    slope = float((xd * bd).sum() / (xd * xd).sum())
    return slope, bb - slope * (x - x.mean())


slope, bc = depth_correct(jt)
pred, tum = call_clusters(jt["cluster"].to_numpy(), bc, cfg)
dj = metrics(ct, pred)
print(f"\nJoint v2 seed 42 depth-corrected (slope {slope:.3f}): {len(tum)} tumor clusters, "
      f"F1 {dj['f1']:.3f} P {dj['precision']:.3f} R {dj['recall']:.3f}  (baseline F1 {base['f1']:.3f}, {len(jt_tumor)} clusters)")

# ---- CNA-only (all segments, seed 42) under the same readout
co, co_tumor = load_run(ARMS / "arm_cnaonly_allbins_s42")
co = co.merge(jt[["cell_name", "logn"]], on="cell_name")
bco = metrics(co["Clone_type"], co["cluster"].isin(co_tumor).astype(int))
s2, bc2 = depth_correct(co)
p2, t2 = call_clusters(co["cluster"].to_numpy(), bc2, cfg)
dc = metrics(co["Clone_type"], p2)
print(f"CNA-only allbins seed 42: baseline F1 {bco['f1']:.3f} (P {bco['precision']:.3f}); depth-corrected "
      f"(slope {s2:.3f}) F1 {dc['f1']:.3f} (P {dc['precision']:.3f}, R {dc['recall']:.3f})")

# ---- normal-dominated clusters called malignant in CNA-only, and where those cells sit in the joint clustering
print("\nCNA-only allbins seed 42: clusters called malignant")
g = co.assign(tum=co["Clone_type"].str.startswith("GBM").fillna(False), nor=(co["Clone_type"] == NORMAL))
summ = g.groupby("cluster").agg(n=("cell_name", "size"), dna_tumor=("tum", "sum"), dna_normal=("nor", "sum"),
                                med_burden=("cna_burden", "median"))
summ["called"] = summ.index.isin(co_tumor)
print(summ[summ.called].sort_values("med_burden", ascending=False).to_string())
bad = summ[summ.called & (summ.dna_tumor <= 1) & (summ.dna_normal >= 20)].index.tolist()
if bad:
    cells_bad = g[g.cluster.isin(bad) & g.nor]["cell_name"]
    jm = jt.set_index("cell_name").loc[cells_bad]
    print(f"Normal-dominated malignant-called clusters {bad}: {len(cells_bad)} DNA-normal cells, "
          f"median burden {np.median(jm['cna_burden']):.3f} vs all DNA-normal {np.median(b[(ct == NORMAL).to_numpy()]):.3f}")
    spread = jm.groupby("cluster").size()
    print(f"In joint v2 seed 42 these cells fall in {len(spread)} clusters, "
          f"{int((~spread.index.isin(jt_tumor)).sum())} called normal; "
          f"{int(jm['cluster'].isin(jt_tumor).sum())} of the cells are called malignant. Per cluster: {spread.to_dict()}")
else:
    print("No normal-dominated cluster was called malignant in this run.")

qt.to_csv(ARMS / "depth_quintiles_v2.tsv", sep="\t", index=False)
(ARMS / "depth_summary_v2.json").write_text(json.dumps({
    "gmm_cfg": cfg, "joint_baseline": base, "joint_depth_corrected": dj, "slope_joint": slope,
    "cnaonly_allbins_s42_baseline": bco, "cnaonly_allbins_s42_depth_corrected": dc, "slope_cnaonly": s2,
    "rho_normal": rho_n, "rho_clone3": rho_c3, "auroc_depth": auc_depth,
    "median_genes": med.to_dict()}, indent=2, default=float))
print("Wrote", ARMS / "depth_summary_v2.json")
