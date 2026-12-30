#!/usr/bin/env python3
"""Threshold-free gain/loss, ploidy proxy, malignant fraction and eps sweep vs CopyKAT failure (scRNA + 6 manuscript Visium sections)."""
from pathlib import Path
import glob, numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant"); RES = ROOT / "gr_revision1/results"; OUT = RES / "near_diploid"
STUDIES = {"Gao": "gao_et_al_2021", "Qian": "qian_et_al_2020", "Lee": "lee_et_al_2020", "Moncada": "moncada_et_al_2020", "Olalekan": "olalekan_2021"}
VIS = {"SN048_A121573_Rep1": "crc_sn048_a121573_rep1", "SN048_A121573_Rep2": "crc_sn048_a121573_rep2",
       "SN048_A416371_Rep1": "crc_sn048_a416371_rep1", "SN048_A416371_Rep2": "crc_sn048_a416371_rep2", "KC3": "tls_kc3", "LC2": "tls_lc2"}
EPS = [0.05, 0.10, 0.15, 0.20]

def labels_3ca(path):
    c = pd.read_csv(path); idc = "cell_name" if "cell_name" in c.columns else c.columns[0]; c[idc] = c[idc].astype(str)
    for col in c.columns:
        v = c[col].astype(str).str.strip().str.lower()
        if (v == "malignant").any(): return pd.Series((v == "malignant").to_numpy(), index=c[idc])
    raise ValueError(path)

def load_cna(path, cells):
    m = pd.read_csv(path, index_col=0)
    m = m.drop(columns=[x for x in ("chrom", "chrompos", "abspos") if x in m.columns], errors="ignore")
    m.index = m.index.astype(str); m.columns = m.columns.astype(str)
    if len(set(m.index) & cells) < len(set(m.columns) & cells): m = m.T
    return m.apply(pd.to_numeric, errors="coerce")          # cells x bins

def feats(X, mal):
    common = [c for c in mal.index if c in X.index]; mal = mal.loc[common]; A = X.loc[common].to_numpy(float)
    T, N = A[mal.values], A[~mal.values]; mt, mn = np.nanmean(T, 0), np.nanmean(N, 0); d = mt - mn
    gm, lm = np.mean(np.clip(d, 0, None)), np.mean(np.clip(-d, 0, None))
    r = dict(n_tumor=len(T), n_normal=len(N), malignant_frac=len(T) / len(common),
             gain_mag=gm, loss_mag=lm, loss_share=lm / (gm + lm) if gm + lm else np.nan, burden_contrast=np.mean(np.abs(d)),
             ploidy_proxy=2 * np.mean(np.exp(d)), normal_offset=np.mean(np.abs(mn)))
    for e in EPS: r[f"LmG_eps{e:.2f}"] = np.mean(mt < -e) - np.mean(mt > e)
    return r

rows = []
for study, dname in STUDIES.items():
    sp = next((ROOT / "datasets" / dname).glob("splits_*"))
    for f in sorted((sp / "cna").glob("CNA.sample_*.csv")):
        s = f.name[len("CNA.sample_"):-4]
        try:
            mal = labels_3ca(sp / "cells_csv" / f"Cells.sample_{s}.csv")
            rows.append(dict(platform="scRNA", study=study, sample=s, **feats(load_cna(f, set(mal.index)), mal)))
        except Exception as ex: print("SKIP", study, s, ex)
t = pd.read_csv(ROOT / "gr_revision1/data/orthogonal_validation/audit/GSE185269_eligible_843_cells.tsv", sep="\t")
mal = pd.Series((t["Clone_type"] != "Normal cell").to_numpy(), index=t["cellid"].astype(str))
rows.append(dict(platform="scRNA", study="Yu (DNA labels)", sample="GSE185269",
                 **feats(load_cna(RES / "gse185269/inputs/GSE185269_CopyKAT_CNA_cells_by_bins.csv", set(mal.index)), mal)))
for sec, rd in VIS.items():
    f = sorted(glob.glob(str(RES / "visium_r3q6" / rd / "copykat" / "*.txt")))
    f = [x for x in f if "bin_by_cell" in x or "CNA_results" in x]
    if not f: print("no CopyKAT matrix:", sec, "->", sorted(glob.glob(str(RES / "visium_r3q6" / rd / "copykat" / "*")))[:6]); continue
    C = pd.read_csv(f[0], sep="\t"); C = C[[c for c in C.columns if str(c).lower() not in ("chrom", "chrompos", "abspos")]]
    C.columns = [str(c).replace(".", "-") for c in C.columns]
    lab = pd.read_csv(RES / "visium_r3q6" / rd / "pathologist_annotations.tsv", sep="\t").set_index("Barcode")["evaluation_label"]
    lab.index = lab.index.astype(str).str.replace(".", "-", regex=False); lab = lab[lab.isin(["Tumor", "Normal"])]
    X = C.T.apply(pd.to_numeric, errors="coerce"); m = (lab == "Tumor")
    rows.append(dict(platform="Visium", study=rd.split("_")[0].upper(), sample=sec, **feats(X, m)))

F = pd.DataFrame(rows)
big = pd.read_csv(OUT / "near_diploid_big_table_eps0.10.tsv", sep="\t", dtype={"sample": str})
F = F.merge(big[["sample", "mean_neutral_tumor", "CopyKAT_precision", "CopyKAT_recall", "CopyKAT_f1", "DeepMalignant_f1"]], on="sample", how="left")
F["CK_fail"] = F["CopyKAT_f1"].fillna(0) < 0.5
F.to_csv(OUT / "ploidy_features.tsv", sep="\t", index=False, float_format="%.4f")

keys = ["malignant_frac", "loss_share", "gain_mag", "loss_mag", "burden_contrast", "ploidy_proxy", "normal_offset", "mean_neutral_tumor"] + [f"LmG_eps{e:.2f}" for e in EPS]
sc = F[F.platform == "scRNA"]; st = []
for k in keys:
    v = sc[[k, "CopyKAT_f1", "CK_fail"]].dropna(); r, p = spearmanr(v[k], v["CopyKAT_f1"])
    st.append(dict(feature=k, rho_vs_CK_F1=r, p=p, median_fail=v.loc[v.CK_fail, k].median(), median_ok=v.loc[~v.CK_fail, k].median(),
                   p_fail_vs_ok=mannwhitneyu(v.loc[v.CK_fail, k], v.loc[~v.CK_fail, k]).pvalue))
st = pd.DataFrame(st); st.to_csv(OUT / "ploidy_features_tests.tsv", sep="\t", index=False, float_format="%.4f")
lmg = sc[[f"LmG_eps{e:.2f}" for e in EPS]].rank().corr(method="spearman")
pd.set_option("display.width", 250, "display.max_rows", 100)
print(F.sort_values("CopyKAT_f1")[["platform", "sample", "malignant_frac", "loss_share", "ploidy_proxy", "burden_contrast",
      "normal_offset", "LmG_eps0.10", "CopyKAT_precision", "CopyKAT_recall", "CopyKAT_f1", "DeepMalignant_f1"]].round(3).to_string(index=False))
print("\nscRNA tests (feature vs CopyKAT F1; fail = F1<0.5):\n", st.round(3).to_string(index=False))
print("\nRank agreement of loss-minus-gain across eps (Spearman):\n", lmg.round(2).to_string())

fig, ax = plt.subplots(figsize=(6.5, 5))
for fail, g in sc.groupby("CK_fail"):
    ax.scatter(g["malignant_frac"], g["loss_share"], s=50, c="#D55E00" if fail else "#0072B2", label="CopyKAT F1 < 0.5" if fail else "CopyKAT F1 ≥ 0.5")
for _, r in sc[sc.CK_fail].iterrows(): ax.annotate(r["sample"], (r["malignant_frac"], r["loss_share"]), fontsize=9, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("Malignant-cell fraction", fontsize=13); ax.set_ylabel("Loss share of CNA departure", fontsize=13)
ax.legend(frameon=False, fontsize=11); fig.tight_layout(); fig.savefig(OUT / "copykat_failure_map.png", dpi=300); fig.savefig(OUT / "copykat_failure_map.pdf")
print("\nSaved to", OUT)
