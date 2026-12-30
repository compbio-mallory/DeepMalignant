#!/usr/bin/env python3
"""Neutral/gain/loss fractions of CNA bins, tumor vs normal, for all benchmark scRNA samples + GSE185269."""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
OUT = ROOT / "gr_revision1/results/near_diploid"; OUT.mkdir(parents=True, exist_ok=True)
STUDIES = {"Gao": "gao_et_al_2021", "Qian": "qian_et_al_2020", "Lee": "lee_et_al_2020",
           "Moncada": "moncada_et_al_2020", "Olalekan": "olalekan_2021"}
EPS = [0.05, 0.10]

def labels_3ca(path):
    c = pd.read_csv(path); idc = "cell_name" if "cell_name" in c.columns else c.columns[0]
    c[idc] = c[idc].astype(str)
    for col in c.columns:
        v = c[col].astype(str).str.strip().str.lower()
        if (v == "malignant").any():
            return pd.Series((v == "malignant").to_numpy(), index=c[idc])
    raise ValueError(f"no Malignant label in {path}: {c.columns.tolist()}")

def load_cna(path, cells):
    m = pd.read_csv(path, index_col=0)
    m = m.drop(columns=[x for x in ("chrom", "chrompos", "abspos") if x in m.columns], errors="ignore")
    m.index = m.index.astype(str); m.columns = m.columns.astype(str)
    if len(set(m.index) & cells) < len(set(m.columns) & cells): m = m.T
    return m.apply(pd.to_numeric, errors="coerce")

def stats(study, sample, cna, mal):
    common = [c for c in mal.index if c in cna.index]; mal = mal.loc[common]; out = []
    for grp, mask in [("tumor", mal.values), ("normal", ~mal.values)]:
        if mask.sum() == 0: continue
        X = cna.loc[np.array(common)[mask]].to_numpy(float); mu = np.nanmean(X, 0)
        for e in EPS:
            out.append(dict(study=study, sample=sample, group=grp, n_cells=int(mask.sum()), n_bins=X.shape[1], eps=e,
                mean_neutral=np.mean(np.abs(mu) < e), mean_gain=np.mean(mu > e), mean_loss=np.mean(mu < -e),
                cell_neutral=np.median(np.mean(np.abs(X) < e, 1)), cell_gain=np.median(np.mean(X > e, 1)),
                cell_loss=np.median(np.mean(X < -e, 1))))
    return out

rows = []
for study, d in STUDIES.items():
    sp = next((ROOT / "datasets" / d).glob("splits_*"))
    for f in sorted((sp / "cna").glob("CNA.sample_*.csv")):
        s = f.name[len("CNA.sample_"):-len(".csv")]; lab = sp / "cells_csv" / f"Cells.sample_{s}.csv"
        try:
            mal = labels_3ca(lab); rows += stats(study, s, load_cna(f, set(mal.index)), mal); print("done", study, s)
        except Exception as ex:
            print("SKIP", study, s, ex)
# GSE185269 (DNA labels)
t = pd.read_csv(ROOT / "gr_revision1/data/orthogonal_validation/audit/GSE185269_eligible_843_cells.tsv", sep="\t")
mal = pd.Series((t["Clone_type"] != "Normal cell").to_numpy(), index=t["cellid"].astype(str))
cna = load_cna(ROOT / "gr_revision1/results/gse185269/inputs/GSE185269_CopyKAT_CNA_cells_by_bins.csv", set(mal.index))
rows += stats("Yu (DNA labels)", "GSE185269", cna, mal)

res = pd.DataFrame(rows); res.to_csv(OUT / "near_diploid_all_samples.tsv", sep="\t", index=False, float_format="%.4f")
w = res[res.eps == 0.10].pivot_table(index=["study", "sample"], columns="group",
        values=["n_cells", "mean_neutral", "mean_gain", "mean_loss", "cell_neutral"])
w.columns = [f"{a}_{b}" for a, b in w.columns]
w = w[["n_cells_tumor", "mean_neutral_tumor", "mean_gain_tumor", "mean_loss_tumor", "cell_neutral_tumor", "cell_neutral_normal", "mean_neutral_normal"]]
w.to_csv(OUT / "near_diploid_summary_eps0.10.tsv", sep="\t", float_format="%.3f")
pd.set_option("display.width", 250); print("\n", w.round(3).to_string())
