#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
EXP = ROOT / "gr_revision1/results/sensitivity_gse185269/prevalence_v1"
OUT = EXP / "summary_v2"
OUT.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    EXP / "manifests/run_manifest.tsv",
    sep="\t"
)

records = []
statuses = []

for row in manifest.itertuples(index=False):
    rid = row.run_id
    path = EXP / "runs_v2" / rid / "evaluation.json"

    if not path.is_file():
        statuses.append({
            "run_id": rid,
            "pct_malignant": row.pct_malignant,
            "seed": row.seed,
            "status": "missing_evaluation"
        })
        continue

    try:
        result = json.loads(path.read_text())

        assert result["run_id"] == rid
        assert result["n_total"] == 400
        assert result["n_true_malignant"] == row.n_malignant
        assert result["n_true_normal"] == row.n_normal
        assert result["cna_segments"] == 12167

        result["pct_malignant"] = row.pct_malignant
        result["seed"] = row.seed

        records.append(result)

        statuses.append({
            "run_id": rid,
            "pct_malignant": row.pct_malignant,
            "seed": row.seed,
            "status": "success"
        })

    except Exception as exc:
        statuses.append({
            "run_id": rid,
            "pct_malignant": row.pct_malignant,
            "seed": row.seed,
            "status": f"invalid_evaluation: {exc}"
        })

status = pd.DataFrame(statuses)
status.to_csv(
    OUT / "run_status.tsv",
    sep="\t",
    index=False
)

if not records:
    raise SystemExit("No valid evaluations available")

df = pd.DataFrame(records).sort_values(
    ["pct_malignant", "seed"]
)

df.to_csv(
    OUT / "per_run_metrics.tsv",
    sep="\t",
    index=False
)

metrics = [
    "precision",
    "recall",
    "specificity",
    "f1",
    "balanced_accuracy",
    "accuracy",
    "mcc",
    "n_pred_malignant",
]

summary = df.groupby("pct_malignant").agg(
    n_success=("run_id", "count"),
    **{
        f"{metric}_{stat}": (metric, stat)
        for metric in metrics
        for stat in ("mean", "std")
    }
).reset_index()

summary["n_expected"] = 5
summary["n_failed_or_missing"] = (
    summary["n_expected"] - summary["n_success"]
)

summary.to_csv(
    OUT / "prevalence_summary.tsv",
    sep="\t",
    index=False
)

print("\n=== PREVALENCE SENSITIVITY RESULTS ===")

display = summary[[
    "pct_malignant",
    "n_success",
    "precision_mean",
    "recall_mean",
    "specificity_mean",
    "f1_mean",
    "f1_std",
    "balanced_accuracy_mean"
]].copy()

print(display.round(4).to_string(index=False))

print("\nTotal successful:", len(df))
print("Expected:", len(manifest))
print("Missing or invalid:", len(manifest) - len(df))
print("\nOutputs:", OUT)
