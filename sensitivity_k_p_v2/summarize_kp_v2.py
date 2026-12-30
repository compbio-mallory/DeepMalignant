#!/usr/bin/env python3
"""Summarize the v2 k x p sweep on Gao (4 samples x 25 configs x seeds 42-44).

Prints the SI table (F1 averaged over the 4 samples, mean +- SD across the 3 seeds),
plus every number the SI paragraph quotes. Writes kp_v2_per_run.tsv and kp_v2_table.tsv.
"""
import glob, os
import numpy as np, pandas as pd

ROOT = "gr_revision1/results/sensitivity_k_p_gao_v2"
TAG = "autocall2_tied"
KS, PS, DEF = [5, 10, 20, 30, 50], [1, 2, 4, 6, 8], (20, 4)


def f1(path):
    d = pd.read_csv(path, sep="\t")
    t = d.true_is_tumor.astype(str).str.lower().isin(["true", "1"]).values
    p = d.pred_is_tumor.astype(int).values == 1
    tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan


rows = []
for f in glob.glob(f"{ROOT}/runs/*/k*_p*/seed_*/run.{TAG}.unsup_cluster_tumor_eval.per_cell.tsv"):
    parts = f.split("/")
    sid, kp, seed = parts[-4], parts[-3], int(parts[-2].split("_")[1])
    k, p = int(kp.split("_")[0][1:]), int(kp.split("_")[1][1:])
    rows.append(dict(sample=sid, k=k, p=p, seed=seed, F1=f1(f)))
df = pd.DataFrame(rows)
df.to_csv(f"{ROOT}/kp_v2_per_run.tsv", sep="\t", index=False)
print(f"runs: {len(df)} (want 300)")

# 4-sample mean per (k, p, seed), then mean +- SD across seeds
m = df.groupby(["k", "p", "seed"]).F1.mean().reset_index()
t = m.groupby(["k", "p"]).F1.agg(["mean", "std"]).reset_index()
t.to_csv(f"{ROOT}/kp_v2_table.tsv", sep="\t", index=False)

print("\n=== F1 averaged over the 4 samples, mean +- SD across seeds 42-44 ===")
print("k  | " + " | ".join(f"p={p}" for p in PS))
for k in KS:
    cells = []
    for p in PS:
        r = t[(t.k == k) & (t.p == p)]
        cells.append(f"{r['mean'].iloc[0]:.3f} +- {r['std'].iloc[0]:.3f}" if len(r) else "   n/a   ")
    print(f"{k:<3}| " + " | ".join(cells))

d0 = t[(t.k == DEF[0]) & (t.p == DEF[1])]["mean"].iloc[0]
best = t.loc[t["mean"].idxmax()]
worst = t.loc[t["mean"].idxmin()]
stable = t[(t.k >= 10) & (t.p >= 4)]["mean"]
print(f"\ndefault (k=20, p=4): {d0:.3f}")
print(f"best: k={int(best.k)}, p={int(best.p)}: {best['mean']:.3f}  (default is {best['mean'] - d0:+.3f} below best)")
print(f"worst: k={int(worst.k)}, p={int(worst.p)}: {worst['mean']:.3f}")
print(f"configs within 0.02 of default: {(abs(t['mean'] - d0) <= 0.02).sum()} of {len(t)}")
print(f"range for 10<=k<=50 and 4<=p<=8: {stable.min():.3f}-{stable.max():.3f}")

# per-sample sensitivity (seed-averaged F1 per config)
ps = df.groupby(["sample", "k", "p"]).F1.mean().reset_index()
print("\nper-sample F1 range across configs (seed-averaged), and max |config - default|:")
for sid, g in ps.groupby("sample"):
    dflt = g[(g.k == DEF[0]) & (g.p == DEF[1])].F1.iloc[0]
    print(f"  {sid}: {g.F1.min():.3f}-{g.F1.max():.3f}   max deviation from default {abs(g.F1 - dflt).max():.3f}")

# reproducibility: k20_p4 should equal the v2 benchmark runs for seeds 42-44
ok = []
for sid in ["DCIS1", "TNBC1", "TNBC2", "TNBC3"]:
    for s in (42, 43, 44):
        a = f"{ROOT}/runs/{sid}/k20_p4/seed_{s}/run.{TAG}.unsup_cluster_tumor_eval.per_cell.tsv"
        b = f"gr_revision1/results/v2_all/gao2021/{sid}/seed_{s}/run.{TAG}.unsup_cluster_tumor_eval.per_cell.tsv"
        if os.path.exists(a) and os.path.exists(b):
            ok.append(abs(f1(a) - f1(b)) < 1e-9)
print(f"\n[CHECK] k20_p4 reproduces v2 benchmark: {sum(ok)}/{len(ok)} runs identical")
