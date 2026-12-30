#!/usr/bin/env python3
"""Evaluate infercna's findMalignant calls against the GSE185269 DNA labels (843 annotated cells)."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path("/gpfs/research/fangroup/pb25e/malignant/gr_revision1")
D = R / "results/sensitivity_cna_methods/gse185269/infercna"
ANN = R / "data/orthogonal_validation/GSE185269/original_geo/GSE185269_scONEseq_GBM_sample_annotation.csv.gz"
OUT = R / "results/gse185269/benchmarks/comparison_v2/GSE185269_infercna_findMalignant_metrics.tsv"
NORMAL, CLONES = "Normal cell", ["GBM clone 1", "GBM clone 2", "GBM clone 3"]

g = pd.read_csv(D / "GSE185269_infercna_findMalignant_groups.tsv", sep="\t")
cells = pd.read_csv(R / "results/gse185269/inputs/GSE185269_CopyKAT_CNA_cells_by_bins.csv", usecols=[0]).iloc[:, 0].astype(str)
print("groups:\n", g.group.value_counts().to_string())
names = [str(x) for x in g.group.unique()]
low = [n.lower().replace("-", "").replace("_", "") for n in names]
mal = [n for n, l in zip(names, low) if "malig" in l and "non" not in l]
if len(mal) != 1:
    sc = pd.read_csv(D / "GSE185269_infercna_cnaCor_cnaSignal.tsv", sep="\t")
    m = g.merge(sc, on="cell_name").groupby("group")["cnaSignal"].mean()
    print("group names not explicit; mean cnaSignal per group:\n", m.to_string())
    mal = [str(m.idxmax())]
print("malignant group used:", mal[0])
malcells = set(g.loc[g.group.astype(str) == mal[0], "cell_name"].astype(str))

ann = pd.read_csv(ANN).rename(columns={"cellid": "cell_name"})
d = pd.DataFrame({"cell_name": cells}).merge(ann[["cell_name", "Clone_type"]], on="cell_name", how="left")
d["pred"] = d.cell_name.isin(malcells).astype(int)
ev = d.Clone_type.isin([NORMAL] + CLONES)
assert ev.sum() == 843, ev.sum()
y = (d.loc[ev, "Clone_type"] != NORMAL).astype(int).to_numpy(); p = d.loc[ev, "pred"].to_numpy()
tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn); f1 = 0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
row = {"method": "infercna", "precision": prec, "recall": rec, "f1": f1, "TP": tp, "FP": fp, "FN": fn,
       "n_evaluable": int(ev.sum()), "n_called_malignant_all": int(d.pred.sum())}
for c in CLONES:
    mk = d.Clone_type == c
    row[c.replace("GBM clone ", "clone") + "_recall"] = d.loc[mk, "pred"].mean()
    row[c.replace("GBM clone ", "clone") + "_n_called"] = f"{int(d.loc[mk, 'pred'].sum())}/{int(mk.sum())}"
pd.DataFrame([row]).to_csv(OUT, sep="\t", index=False, float_format="%.4f")
print(pd.DataFrame([row]).round(4).T.to_string(header=False))
print("Wrote", OUT)
