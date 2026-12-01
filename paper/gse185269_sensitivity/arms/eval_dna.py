#!/usr/bin/env python3
"""Evaluate one arm/seed against GSE185269 DNA labels; join by cell_name (per_cell.tsv)."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

NORMAL = "Normal cell"
GROUPS = [NORMAL, "GBM clone 1", "GBM clone 2", "GBM clone 3"]
ap = argparse.ArgumentParser()
ap.add_argument("--prefix", required=True, help="autocall out_prefix")
ap.add_argument("--annotation", required=True)
ap.add_argument("--arm", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out_tsv", required=True)
a = ap.parse_args()

pc = pd.read_csv(f"{a.prefix}.per_cell.tsv", sep="\t")
assert pc["cell_name"].is_unique
tumor = {int(x) for x in Path(f"{a.prefix}.tumor_clusters.txt").read_text().split()}
ann = pd.read_csv(a.annotation).rename(columns={"cellid": "cell_name"})
d = pc.merge(ann[["cell_name", "Clone_type"]], on="cell_name", how="left", validate="one_to_one")
ev = d["Clone_type"].isin(GROUPS).to_numpy()
assert ev.sum() == 843, f"expected 843 DNA-annotated cells, got {ev.sum()}"
y = (d.loc[ev, "Clone_type"] != NORMAL).astype(int).to_numpy()
pred = d["cluster"].astype(int).isin(tumor).astype(int).to_numpy()
cl = d.loc[ev, "cluster"].astype(int).to_numpy()
orc = np.zeros_like(y)
for k in np.unique(cl):
    m = cl == k; orc[m] = int(y[m].mean() >= 0.5)
row = {"arm": a.arm, "seed": a.seed, "n_cells": len(d), "n_clusters": d["cluster"].nunique(),
       "n_tumor_clusters": len(tumor), "f1": f1_score(y, pred[ev]),
       "precision": precision_score(y, pred[ev], zero_division=0), "recall": recall_score(y, pred[ev]),
       "oracle_cluster_f1": f1_score(y, orc)}
for c in GROUPS[1:]:
    m = (d["Clone_type"] == c).to_numpy(); row[c.replace("GBM clone ", "clone") + "_recall"] = pred[m].mean()
pd.DataFrame([row]).to_csv(a.out_tsv, sep="\t", index=False, float_format="%.4f")
print(pd.DataFrame([row]).round(4).to_string(index=False))
