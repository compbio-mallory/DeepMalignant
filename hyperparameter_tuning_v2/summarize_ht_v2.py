#!/usr/bin/env python3
"""Summarize the v2 hyperparameter runs (Gao, 7 configs x 4 samples x seeds 42-46).

Writes
  ht_v2_per_run.tsv      one row per config x sample x seed (precision, recall, F1)
  ht_v2_by_config.tsv    per config: mean over the 4 samples for seed 42, and the
                         mean +- SD across seeds of the 4-sample mean
and prints both, plus a check that 'base' seed 42 reproduces the v2 benchmark run.
"""
import os, glob
import numpy as np, pandas as pd

ROOT = "gr_revision1/results/ht_v2/gao2021"
TAG = "autocall2_tied"
ORDER = ["base", "heads2", "heads4", "lat32", "lat8", "lr1e-4", "lr1e-2"]
LABEL = {"base": "(64,16,1,1e-3)", "heads2": "(64,16,2,1e-3)", "heads4": "(64,16,4,1e-3)",
         "lat32": "(64,32,1,1e-3)", "lat8": "(64,8,1,1e-3)",
         "lr1e-4": "(64,16,1,1e-4)", "lr1e-2": "(64,16,1,1e-2)"}


def prf(path):
    d = pd.read_csv(path, sep="\t")
    t = d.true_is_tumor.astype(str).str.lower().isin(["true", "1"]).values
    p = d.pred_is_tumor.astype(int).values == 1
    tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
    P = tp / (tp + fp) if tp + fp else np.nan
    R = tp / (tp + fn) if tp + fn else np.nan
    F = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    return P, R, F


rows = []
for f in sorted(glob.glob(f"{ROOT}/*/*/seed_*/run.{TAG}.unsup_cluster_tumor_eval.per_cell.tsv")):
    cfg, sid, seed = f.split("/")[-4], f.split("/")[-3], int(f.split("/")[-2].split("_")[1])
    P, R, F = prf(f)
    rows.append(dict(config=cfg, setting=LABEL.get(cfg, cfg), sample=sid, seed=seed, precision=P, recall=R, F1=F))
df = pd.DataFrame(rows)
df.to_csv(f"{ROOT}/ht_v2_per_run.tsv", sep="\t", index=False)
n = df.groupby("config").size().reindex(ORDER)
print("runs per config (want 20):", n.to_dict())

# 4-sample mean per config x seed, then summaries
m = df.groupby(["config", "seed"])[["precision", "recall", "F1"]].mean().reset_index()
out = []
for cfg in ORDER:
    s = m[m.config == cfg]
    if s.empty: continue
    r = {"config": cfg, "setting": LABEL[cfg]}
    s42 = s[s.seed == 42]
    for k in ("precision", "recall", "F1"):
        r[f"{k}_seed42"] = float(s42[k].iloc[0]) if len(s42) else np.nan
        r[f"{k}_mean_seeds"] = s[k].mean()
        r[f"{k}_sd_seeds"] = s[k].std(ddof=1)
    r["n_seeds"] = len(s)
    out.append(r)
summ = pd.DataFrame(out)
summ.to_csv(f"{ROOT}/ht_v2_by_config.tsv", sep="\t", index=False)
pd.set_option("display.width", 250)
print("\n=== mean over the 4 Gao samples: seed 42 | mean +- SD across seeds 42-46 ===")
for _, r in summ.iterrows():
    print(f"{r.setting:16s}  P {r.precision_seed42:.4f}  R {r.recall_seed42:.4f}  F1 {r.F1_seed42:.4f}   |   "
          f"P {r.precision_mean_seeds:.4f}+-{r.precision_sd_seeds:.4f}  R {r.recall_mean_seeds:.4f}+-{r.recall_sd_seeds:.4f}  "
          f"F1 {r.F1_mean_seeds:.4f}+-{r.F1_sd_seeds:.4f}  (n={r.n_seeds})")

# reproducibility check against the v2 benchmark run
ref = []
for sid in ["DCIS1", "TNBC1", "TNBC2", "TNBC3"]:
    f = f"gr_revision1/results/v2_all/gao2021/{sid}/seed_42/run.{TAG}.unsup_cluster_tumor_eval.per_cell.tsv"
    if os.path.exists(f): ref.append(prf(f)[2])
b = df[(df.config == "base") & (df.seed == 42)].sort_values("sample").F1.values
print("\n[CHECK] base seed 42 per-sample F1:", np.round(b, 4), " v2 benchmark:", np.round(ref, 4))
