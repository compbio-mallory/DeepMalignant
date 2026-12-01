#!/usr/bin/env python3
import argparse
import json
import os
import pandas as pd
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
        bad = df.loc[y.isna(), ["cell_name"]].head()
        raise ValueError(f"Could not parse tumor/normal labels in {per_cell_tsv}. Example bad rows:\n{bad}")

    out = pd.DataFrame({
        "cell_name": df["cell_name"].astype(str),
        "label": y.astype(int)
    })
    return out

def aligned_vmeasure(path_a, path_b):
    a = load_binary_labels(path_a)
    b = load_binary_labels(path_b)
    merged = a.merge(b, on="cell_name", suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError(f"No overlapping cells between\n{path_a}\nand\n{path_b}")
    v = v_measure_score(merged["label_a"], merged["label_b"])
    return v, 1.0 - v, len(merged)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_per_cell", required=True)
    ap.add_argument("--perturbed_per_cell", required=True)
    ap.add_argument("--pathway_name", required=True)
    ap.add_argument("--gene_count", type=int, default=None)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    v, one_minus_v, n_overlap = aligned_vmeasure(args.baseline_per_cell, args.perturbed_per_cell)

    out = {
        "pathway_name": args.pathway_name,
        "gene_count": args.gene_count,
        "v_measure": v,
        "one_minus_v_measure": one_minus_v,
        "score": one_minus_v,
        "metric": "V-measure on final tumor/normal labels",
        "n_overlap_cells": n_overlap,
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()