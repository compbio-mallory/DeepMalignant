#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


def load_binary_labels(per_cell_tsv: str) -> pd.DataFrame:
    df = pd.read_csv(per_cell_tsv, sep="\t")
    if "cell_name" not in df.columns or "pred_is_tumor" not in df.columns:
        raise ValueError(f"{per_cell_tsv} must contain cell_name and pred_is_tumor")
    df = df[["cell_name", "pred_is_tumor"]].copy()
    df["cell_name"] = df["cell_name"].astype(str)
    df["pred_is_tumor"] = pd.to_numeric(df["pred_is_tumor"], errors="raise").astype(int)
    return df


def aligned_ari(path_a: str, path_b: str) -> float:
    a = load_binary_labels(path_a)
    b = load_binary_labels(path_b)

    merged = a.merge(b, on="cell_name", suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError(f"No overlapping cells between:\n{path_a}\nand\n{path_b}")

    y_a = merged["pred_is_tumor_a"].to_numpy(dtype=int)
    y_b = merged["pred_is_tumor_b"].to_numpy(dtype=int)
    return float(adjusted_rand_score(y_a, y_b))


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

    obs_ari = aligned_ari(args.baseline_per_cell, args.observed_per_cell)
    obs_score = 1.0 - obs_ari

    null_scores = []
    rows = []
    for p in args.null_per_cell_paths:
        ari = aligned_ari(args.baseline_per_cell, p)
        score = 1.0 - ari
        null_scores.append(score)
        rows.append((p, ari, score))

    null_scores = np.array(null_scores, dtype=float)
    mu = float(np.mean(null_scores))
    sd = float(np.std(null_scores, ddof=1)) if len(null_scores) > 1 else 0.0
    z = (obs_score - mu) / sd if sd > 0 else np.nan
    p_emp = (1.0 + float(np.sum(null_scores >= obs_score))) / (len(null_scores) + 1.0)

    with open(args.out_tsv, "w") as f:
        f.write("null_run\tari\tone_minus_ari\n")
        for p, ari, score in rows:
            f.write(f"{p}\t{ari}\t{score}\n")

    out = {
        "pathway_name": args.pathway_name,
        "gene_count": args.gene_count,
        "observed_ari": float(obs_ari),
        "observed_score": float(obs_score),
        "null_mean": mu,
        "null_sd": sd,
        "z_score": float(z) if np.isfinite(z) else None,
        "empirical_p_value": p_emp,
        "n_null": int(len(null_scores)),
        "metric": "ARI on final tumor/normal labels",
    }

    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()