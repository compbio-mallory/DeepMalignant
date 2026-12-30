#!/usr/bin/env python3
"""Near-diploid stats (eps 0.10) for scRNA + annotated Visium sections, with CopyKAT P/R/F1 and DeepMalignant v2 F1."""
from pathlib import Path
import glob, numpy as np, pandas as pd
R = Path("/gpfs/research/fangroup/pb25e/malignant/gr_revision1/results"); ST = R / "visium_r3q6"; EPS = 0.10

def stats(C, tum, nor):
    mt, mn = C[tum].mean(1), C[nor].mean(1)
    return dict(n_cells_tumor=len(tum), n_cells_normal=len(nor),
                mean_neutral_tumor=(mt.abs() <= EPS).mean(), mean_gain_tumor=(mt > EPS).mean(), mean_loss_tumor=(mt < -EPS).mean(),
                cell_neutral_tumor=(C[tum].abs() <= EPS).mean(0).median(), cell_neutral_normal=(C[nor].abs() <= EPS).mean(0).median(),
                mean_neutral_normal=(mn.abs() <= EPS).mean())

# ---- scRNA: existing summary + v2 benchmark
sc = pd.read_csv(R / "near_diploid/near_diploid_summary_eps0.10.tsv", sep="\t"); sc["sample"] = sc["sample"].astype(str); sc["platform"] = "scRNA"
raw = pd.read_csv(R / "benchmark_v2_tied/benchmark_per_sample_v2.tsv", sep="\t", header=None, dtype=str)
met, mth = raw.iloc[0].tolist(), raw.iloc[1].tolist(); body = raw.iloc[2:]
body = body[body.iloc[:, 1].notna() & (body.iloc[:, 1].str.strip() != "")]
bm = pd.DataFrame({"sample": body.iloc[:, 1].str.strip().values})
for i in range(2, raw.shape[1]):
    if mth[i] in ("CopyKAT", "DeepMalignant"):
        bm[f"{mth[i]}_{met[i]}"] = pd.to_numeric(body.iloc[:, i], errors="coerce").values
bm = pd.concat([bm, pd.DataFrame([{"sample": "GSE185269", "CopyKAT_precision": np.nan, "CopyKAT_recall": 0.0,
                                   "CopyKAT_f1": 0.0, "DeepMalignant_f1": 0.9235}])])
sc = sc.merge(bm, on="sample", how="left")

# ---- Visium: CopyKAT matrix + pathologist labels
rows = []
dmv2 = pd.read_csv(R / "visium_v2/plots_matching_CF/metrics_seed42.tsv", sep="\t")
for pname in ("crc_panel", "tls_panel"):
    elig = pd.read_csv(ST / pname / "panel_eligibility.tsv", sep="\t"); elig = elig[elig.eligible]
    long = pd.read_csv(ST / pname / "figures_tables" / f"{pname}_precision_recall_f1_long.tsv", sep="\t")
    for e in elig.itertuples():
        f = sorted(glob.glob(str(ST / e.results_dir / "copykat" / "*final_results_bin_by_cell.txt")))
        if not f: print("no CopyKAT matrix:", e.section); continue
        C = pd.read_csv(f[0], sep="\t")
        C = C[[c for c in C.columns if str(c).lower() not in ("chrom", "chrompos", "abspos", "chr", "start", "end")]]
        C.columns = [str(c).replace(".", "-") for c in C.columns]
        lab = pd.read_csv(ST / e.results_dir / "pathologist_annotations.tsv", sep="\t").set_index("Barcode")["evaluation_label"]
        lab.index = lab.index.astype(str).str.replace(".", "-", regex=False); lab = lab.reindex(C.columns)
        tum, nor = lab.index[lab == "Tumor"].tolist(), lab.index[lab == "Normal"].tolist()
        if len(tum) < 10 or len(nor) < 10: print(f"too few labelled spots in {e.section}: T={len(tum)} N={len(nor)}"); continue
        r = dict(study=pname.replace("_panel", "").upper(), sample=e.section, platform="Visium", **stats(C, tum, nor))
        ck = long[(long.section == e.section) & (long.method == "CopyKAT")]
        if len(ck): r.update(CopyKAT_precision=ck.precision.iloc[0], CopyKAT_recall=ck.recall.iloc[0], CopyKAT_f1=ck.F1.iloc[0])
        dm = dmv2[(dmv2.section == e.section) & (dmv2.panel == "deepmalignant")]
        if len(dm): r["DeepMalignant_f1"] = dm.F1.iloc[0]
        rows.append(r)
big = pd.concat([sc, pd.DataFrame(rows)], ignore_index=True)
big["loss_minus_gain"] = big["mean_loss_tumor"] - big["mean_gain_tumor"]
cols = ["platform", "study", "sample", "n_cells_tumor", "mean_neutral_tumor", "mean_gain_tumor", "mean_loss_tumor", "loss_minus_gain",
        "cell_neutral_tumor", "cell_neutral_normal", "mean_neutral_normal", "CopyKAT_precision", "CopyKAT_recall", "CopyKAT_f1", "DeepMalignant_f1"]
big = big[[c for c in cols if c in big.columns]].sort_values("mean_neutral_tumor", ascending=False)
out = R / "near_diploid/near_diploid_big_table_eps0.10.tsv"; big.to_csv(out, sep="\t", index=False, float_format="%.3f")
pd.set_option("display.width", 250, "display.max_rows", 100); print(big.round(3).to_string(index=False)); print("\nSaved", out)
