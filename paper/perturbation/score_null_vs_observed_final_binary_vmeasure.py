#!/usr/bin/env python3
import argparse
import json
import os
import pandas as pd
import numpy as np
from sklearn.metrics import v_measure_score

def load_binary_labels(per_cell_tsv):
    df = pd.read_csv(per_cell_tsv, sep="\t")
    if "cell_name" not in df.columns:
        raise ValueError(f"{per_cell_tsv} must contain cell_name")

    if "pred_is_tumor" in df.columns:
        vals = df["pred_is_tumor"]
        if vals.dtype == object:
            y = vals.astype(str).str.lower().map({
                "true": 1, "false": 0,
                "1": 1, "0": 0,
                "tumor": 1, "normal": 0
            })
        else:
            y = vals.astype(int)
    elif "pred_label" in df.columns:
        y = df["pred_label"].astype(str).str.lower().map({
            "tumor": 1, "normal": 0
        })
    else:
        raise ValueError(f"{per_cell_tsv} must contain pred_is_tumor or pred_label")

    if y.isna().any():
        raise ValueError(f"Could not parse tumor/normal labels in {per_cell_tsv}")

    return pd.DataFrame({
        "cell_name": df["cell_name"].astype(str),
        "label": y.astype(int)
    })

def aligned_vmeasure(path_a, path_b):
    a = load_binary_labels(path_a)
    b = load_binary_labels(path_b)
    merged = a.merge(b, on="cell_name", suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError(f"No overlapping cells between\n{path_a}\nand\n{path_b}")
    v = v_measure_score(merged["label_a"], merged["label_b"])
    return v

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_per_cell", required=True)
    ap.add_argument("--observed_per_cell", required=True)
    ap.add_argument("--null_per_cell_paths", nargs="+", required=True)
    ap.add_argument("--pathway_name", required=True)
    ap.add_argument("--gene_count", type=int, required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--out_tsv", required=True)
    args = ap.parse_args()

    observed_v = aligned_vmeasure(args.baseline_per_cell, args.observed_per_cell)
    observed_score = 1.0 - observed_v

    rows = []
    for p in args.null_per_cell_paths:
        v = aligned_vmeasure(args.baseline_per_cell, p)
        rows.append({
            "null_run": p,
            "v_measure": v,
            "one_minus_v_measure": 1.0 - v
        })

    null_df = pd.DataFrame(rows)
    null_scores = null_df["one_minus_v_measure"].values

    null_mean = float(np.mean(null_scores))
    null_sd = float(np.std(null_scores, ddof=1)) if len(null_scores) > 1 else 0.0
    z_score = (observed_score - null_mean) / null_sd if null_sd > 0 else np.nan
    empirical_p_value = (1.0 + np.sum(null_scores >= observed_score)) / (len(null_scores) + 1.0)

    summary = {
        "pathway_name": args.pathway_name,
        "gene_count": args.gene_count,
        "observed_v_measure": observed_v,
        "observed_score": observed_score,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "z_score": z_score,
        "empirical_p_value": empirical_p_value,
        "n_null": int(len(null_scores)),
        "metric": "1 - V-measure on final tumor/normal labels",
        "delta_vs_null_mean": observed_score - null_mean,
    }

    os.makedirs(os.path.dirname(args.out_tsv), exist_ok=True)
    null_df.to_csv(args.out_tsv, sep="\t", index=False)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()