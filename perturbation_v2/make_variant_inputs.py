#!/usr/bin/env python3
"""
Re-express the already-scored perturbation results under an alternative score,
writing a scores TSV + null_summary tree that combined_perturbation_plot_v2.py reads.
No rescoring of runs needed: the scored tables already hold V(G,T0) and V(G,Tp).

  --mode dV     score = V(G,T0) - V(G,Tp)                      (option B)
  --mode Sthr   score = 1 - V(G,Tp)/V(G,T0), samples with
                V(G,T0) < --thr removed                        (option A)
"""
import argparse, json, os, glob
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="gr_revision1/results/perturbation_v2")
ap.add_argument("--mode", choices=["dV", "Sthr"], required=True)
ap.add_argument("--thr", type=float, default=0.1)
a = ap.parse_args()

tag = "dV" if a.mode == "dV" else f"S_v0ge{a.thr:g}"
out = os.path.join(a.root, f"variant_{tag}")


def rescore(d):
    if a.mode == "dV":
        return d["v_gt_baseline"] - d["v_gt_perturbed"]
    return d["score"]


df = pd.read_csv(os.path.join(a.root, "scores", "pathway_scores_v2.tsv"), sep="\t")
if a.mode == "Sthr":
    drop = sorted(df.loc[df.v_gt_baseline < a.thr, "sample"].unique())
    print(f"[INFO] dropping samples with V(G,T0) < {a.thr}: {drop}")
    df = df[df.v_gt_baseline >= a.thr].copy()
df["score"] = rescore(df)
os.makedirs(os.path.join(out, "scores"), exist_ok=True)
df.to_csv(os.path.join(out, "scores", "pathway_scores.tsv"), sep="\t", index=False)

for sj in glob.glob(os.path.join(a.root, "null_summary", "*", "*", "*", "summary.json")):
    rel = os.path.relpath(os.path.dirname(sj), os.path.join(a.root, "null_summary"))
    s = json.load(open(sj))
    nd = pd.read_csv(os.path.join(os.path.dirname(sj), "null_scores.tsv"), sep="\t")
    if a.mode == "Sthr" and s["v_gt_baseline"] < a.thr:
        continue
    nd["score"] = rescore(nd)
    obs = rescore(s)
    ns = nd["score"].dropna().values
    s.update({"score": obs, "observed_score": obs, "null_mean": float(ns.mean()),
              "null_sd": float(ns.std(ddof=1)),
              "empirical_p_value": float((1 + np.sum(ns >= obs)) / (len(ns) + 1)),
              "metric": tag})
    od = os.path.join(out, "null_summary", rel)
    os.makedirs(od, exist_ok=True)
    nd.to_csv(os.path.join(od, "null_scores.tsv"), sep="\t", index=False)
    json.dump(s, open(os.path.join(od, "summary.json"), "w"), indent=2)

print(f"[OK] {out}  (score range {df.score.min():.3f} .. {df.score.max():.3f})")
