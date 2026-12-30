#!/usr/bin/env python3

import os
import re
import glob
import pandas as pd

ROOT = "results/autocall2_locked_v1"
AUTO_TAG = "autocall2_centerNone_v1"

rows = []

datasets = sorted(
    d for d in os.listdir(ROOT)
    if os.path.isdir(os.path.join(ROOT, d))
)

for dataset in datasets:
    per_sample_dir = os.path.join(ROOT, dataset, "per_sample")
    if not os.path.isdir(per_sample_dir):
        continue

    pattern = os.path.join(
        per_sample_dir,
        "*",
        f"run.{AUTO_TAG}.unsup_cluster_tumor_eval.summary.txt"
    )

    for path in glob.glob(pattern):
        sample = path.split(os.sep)[-2]

        with open(path) as f:
            txt = f.read()

        # Extract TP FP FN TN
        m_counts = re.search(r"TP FP FN TN = (\d+) (\d+) (\d+) (\d+)", txt)
        m_scores = re.search(
            r"acc=([0-9.]+)\s+precision=([0-9.]+)\s+recall=([0-9.]+)\s+f1=([0-9.]+)",
            txt
        )

        if not (m_counts and m_scores):
            print(f"[WARN] Could not parse: {path}")
            continue

        TP, FP, FN, TN = map(int, m_counts.groups())
        acc, precision, recall, f1 = map(float, m_scores.groups())

        rows.append({
            "dataset": dataset,
            "sample": sample,
            "TP": TP,
            "FP": FP,
            "FN": FN,
            "TN": TN,
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

df = pd.DataFrame(rows)
df = df.sort_values(["dataset", "sample"])

out_tsv = os.path.join(ROOT, "autocall2_centerNone_v1_all_metrics.tsv")
df.to_csv(out_tsv, sep="\t", index=False)

print(f"[OK] wrote: {out_tsv}")
print(df.head())
