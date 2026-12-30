#!/usr/bin/env python3
"""One-sided z-test of each observed pathway perturbation score against its matched-size null.
   z = (S_obs - mean(S_null)) / SD(S_null), p = 1 - Phi(z)  (H1: pathway removal hurts more than random).
   Also reports the empirical p, Benjamini-Hochberg q over all tests, and a normality check of each null."""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy.stats import norm, shapiro, skew

ap = argparse.ArgumentParser()
ap.add_argument("--null_root", required=True, help=".../variant_S_v0ge0.1/null_summary")
ap.add_argument("--out_tsv", required=True)
a = ap.parse_args()

rows = []
for sj in sorted(glob.glob(os.path.join(a.null_root, "*", "*", "*", "summary.json"))):
    d = os.path.dirname(sj); ds, sid, pw = d.split(os.sep)[-3:]
    obs = float(json.load(open(sj))["observed_score"])
    nt = pd.read_csv(os.path.join(d, "null_scores.tsv"), sep="\t")
    col = "score" if "score" in nt.columns else "one_minus_v_measure"
    nv = pd.to_numeric(nt[col], errors="coerce").dropna().to_numpy()
    mu, sd = nv.mean(), nv.std(ddof=1)
    z = (obs - mu) / sd if sd > 0 else np.nan
    rows.append({"dataset": ds, "sample": sid, "pathway": pw, "B": len(nv), "observed_S": obs,
                 "null_mean": mu, "null_sd": sd, "z": z, "p_z": norm.sf(z) if np.isfinite(z) else np.nan,
                 "p_empirical": (1 + (nv >= obs).sum()) / (len(nv) + 1),
                 "null_skew": skew(nv), "null_shapiro_p": shapiro(nv).pvalue if len(nv) >= 3 else np.nan})
df = pd.DataFrame(rows)
p = df["p_z"].to_numpy(); m = np.isfinite(p).sum(); order = np.argsort(p)
q = np.full_like(p, np.nan); prev = 1.0
for rank in range(m, 0, -1):            # BH step-up
    i = order[rank - 1]; prev = min(prev, p[i] * m / rank); q[i] = prev
df["q_BH"] = q
df.to_csv(a.out_tsv, sep="\t", index=False, float_format="%.6g")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(df.sort_values("p_z").round(4).to_string(index=False))
print(f"\nTests: {len(df)}  | p_z < 0.05: {(df.p_z < 0.05).sum()}  | q_BH < 0.05: {(df.q_BH < 0.05).sum()}"
      f"  | smallest p_z: {df.p_z.min():.4g} ({df.loc[df.p_z.idxmin(), ['sample', 'pathway']].tolist()})")
print(f"Nulls with Shapiro p < 0.05 (non-normal): {(df.null_shapiro_p < 0.05).sum()} of {len(df)}; "
      f"|skew| range {df.null_skew.abs().min():.2f}-{df.null_skew.abs().max():.2f}")
print("Wrote", a.out_tsv)
