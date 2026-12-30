#!/usr/bin/env python3
"""
Perturbation score with ground truth (revised Methods):

    S = 1 - V(G, T_p) / V(G, T_0)

G   = ground-truth tumor/normal labels
T_0 = final binary calls of the unperturbed (baseline) model
T_p = final binary calls of the perturbed model (pathway removed, constant CNA
      weights, or random same-size gene removal for the null)

Ground truth and predictions are both read from the per-cell tables written by
eval_unsup_tumor_clusters.py, so G is defined exactly as in the benchmark.
Every V-measure is computed on the cells shared by all tables involved.

Observed mode : --perturbed_per_cell X --out_json Y
Null mode     : add --null_per_cell_paths ... --out_tsv Z
                (summary.json gets observed_score / null stats / empirical p)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import v_measure_score

PRED_COLS = ["pred_is_tumor", "pred_label"]
TRUTH_COLS = ["true_is_tumor", "is_tumor_true", "gt_is_tumor", "truth_is_tumor",
              "true_label", "gt_label", "truth", "y_true", "is_tumor"]
MAP = {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0,
       "tumor": 1, "normal": 0, "malignant": 1, "non-malignant": 0, "nonmalignant": 0}


def to_binary(s, path, col):
    y = s.astype(str).str.strip().str.lower().map(MAP)
    if y.isna().any():
        bad = s[y.isna()].astype(str).unique()[:5]
        raise ValueError(f"{path}: cannot parse column '{col}' values {list(bad)}")
    return y.astype(int)


def pick(df, wanted, override, path, what):
    if override:
        if override not in df.columns:
            raise ValueError(f"{path}: --{what}_col '{override}' not in {list(df.columns)}")
        return override
    for c in wanted:
        if c in df.columns:
            return c
    raise ValueError(f"{path}: no {what} column found; columns are {list(df.columns)}. "
                     f"Pass --{what}_col.")


def load(path, truth_col=None, pred_col=None, need_truth=False):
    df = pd.read_csv(path, sep="\t")
    if "cell_name" not in df.columns:
        raise ValueError(f"{path} must contain cell_name")
    out = pd.DataFrame({"cell_name": df["cell_name"].astype(str)})
    pc = pick(df, PRED_COLS, pred_col, path, "pred")
    out["pred"] = to_binary(df[pc], path, pc)
    if need_truth:
        tc = pick(df, TRUTH_COLS, truth_col, path, "truth")
        out["truth"] = to_binary(df[tc], path, tc)
    return out.drop_duplicates("cell_name").set_index("cell_name")


def score(base, pert):
    """base has truth+pred (T_0); pert has pred (T_p). Shared cells only."""
    common = base.index.intersection(pert.index)
    if len(common) == 0:
        raise ValueError("no overlapping cells between baseline and perturbed")
    b = base.loc[common]
    p = pert.loc[common]
    v0 = v_measure_score(b["truth"], b["pred"])
    vp = v_measure_score(b["truth"], p["pred"])
    s = 1.0 - vp / v0 if v0 > 0 else np.nan
    v_agree = v_measure_score(b["pred"], p["pred"])  # old metric, for reference
    return {"score": s, "v_gt_baseline": v0, "v_gt_perturbed": vp,
            "one_minus_v_baseline_vs_perturbed": 1.0 - v_agree,
            "n_overlap_cells": int(len(common))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_per_cell", required=True)
    ap.add_argument("--perturbed_per_cell", required=True)
    ap.add_argument("--null_per_cell_paths", nargs="*", default=None)
    ap.add_argument("--pathway_name", required=True)
    ap.add_argument("--gene_count", default=None)
    ap.add_argument("--truth_col", default=None)
    ap.add_argument("--pred_col", default=None)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--out_tsv", default=None)
    a = ap.parse_args()

    base = load(a.baseline_per_cell, a.truth_col, a.pred_col, need_truth=True)
    obs = score(base, load(a.perturbed_per_cell, pred_col=a.pred_col))

    out = {"pathway_name": a.pathway_name,
           "gene_count": None if a.gene_count in (None, "NA") else int(a.gene_count),
           "metric": "S = 1 - V(G,T_p)/V(G,T_0), final tumor/normal labels",
           **obs, "observed_score": obs["score"]}

    if a.null_per_cell_paths:
        if not a.out_tsv:
            raise ValueError("--out_tsv required with --null_per_cell_paths")
        rows = []
        for p in a.null_per_cell_paths:
            r = score(base, load(p, pred_col=a.pred_col))
            rows.append({"null_run": p, **r})
        nd = pd.DataFrame(rows)
        ns = nd["score"].dropna().values
        mu = float(np.mean(ns))
        sd = float(np.std(ns, ddof=1)) if len(ns) > 1 else 0.0
        out.update({
            "null_mean": mu, "null_sd": sd, "n_null": int(len(ns)),
            "z_score": (obs["score"] - mu) / sd if sd > 0 else None,
            "empirical_p_value": float((1 + np.sum(ns >= obs["score"])) / (len(ns) + 1)),
            "delta_vs_null_mean": obs["score"] - mu,
        })
        os.makedirs(os.path.dirname(os.path.abspath(a.out_tsv)), exist_ok=True)
        nd.to_csv(a.out_tsv, sep="\t", index=False)

    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "metric"}, indent=2))


if __name__ == "__main__":
    main()
