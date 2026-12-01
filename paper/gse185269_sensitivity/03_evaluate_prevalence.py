#!/usr/bin/env python3
"""Evaluate independently generated DeepMalignant predictions against DNA labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
EXP = ROOT / "gr_revision1/results/sensitivity_gse185269/prevalence_v1"

TAG = "autocall2_fullCNA_centerNone_v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", required=True)
    args = ap.parse_args()

    rid = args.run_id
    run_dir = EXP / "runs" / rid
    prefix = run_dir / f"deepmalignant.{TAG}"

    truth_path = EXP / "truth" / f"{rid}.truth.tsv"
    percell_path = Path(str(prefix) + ".per_cell.tsv")
    meta_path = Path(str(prefix) + ".meta.json")
    output_path = run_dir / "evaluation.json"

    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {output_path}"
        )

    truth = pd.read_csv(truth_path, sep="\t")
    pred = pd.read_csv(percell_path, sep="\t")
    meta = json.loads(meta_path.read_text())

    assert len(truth) == 400
    assert len(pred) == 400
    assert meta["aligned_cells_used"] == 400
    assert meta["cna_segments"] == 12167
    assert truth["cellid"].is_unique
    assert pred["cell_name"].is_unique

    tumor_clusters = set(map(int, meta["tumor_clusters"]))

    pred["predicted_malignant"] = (
        pred["cluster"].astype(int)
        .isin(tumor_clusters)
        .astype(int)
    )

    df = truth.merge(
        pred[[
            "cell_name",
            "cluster",
            "predicted_malignant"
        ]],
        left_on="cellid",
        right_on="cell_name",
        how="left",
        validate="one_to_one",
    )

    assert len(df) == 400
    assert df["predicted_malignant"].notna().all()
    assert set(df["is_malignant"]) == {0, 1}

    y = df["is_malignant"].astype(int).to_numpy()
    p = df["predicted_malignant"].astype(int).to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y, p, labels=[0, 1]
    ).ravel()

    result = {
        "run_id": rid,
        "n_total": len(df),
        "n_true_malignant": int(y.sum()),
        "n_true_normal": int((y == 0).sum()),
        "actual_fraction": float(y.mean()),
        "n_pred_malignant": int(p.sum()),
        "n_pred_normal": int((p == 0).sum()),
        "n_clusters": int(df["cluster"].nunique()),
        "n_tumor_clusters": len(tumor_clusters),
        "refined": bool(meta["refined"]),
        "cna_segments": int(meta["cna_segments"]),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "accuracy": float(accuracy_score(y, p)),
        "precision": float(
            precision_score(y, p, zero_division=0)
        ),
        "recall": float(
            recall_score(y, p, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y, p, zero_division=0)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, p)
        ),
        "mcc": float(matthews_corrcoef(y, p)),
    }

    for group in ("clone1", "clone2", "clone3"):
        mask = df["dna_group"] == group
        n = int(mask.sum())
        result[f"{group}_n"] = n
        result[f"{group}_recall"] = (
            float(df.loc[mask, "predicted_malignant"].mean())
            if n else None
        )

    output_path.write_text(
        json.dumps(result, indent=2) + "\n"
    )

    print(f"\n=== {rid} ===")
    print(
        f"True malignant: {result['n_true_malignant']} "
        f"({result['actual_fraction']:.0%})"
    )
    print("Predicted malignant:", result["n_pred_malignant"])

    print("\n=== CONFUSION MATRIX ===")
    print(f"TN={tn} FP={fp}")
    print(f"FN={fn} TP={tp}")

    print("\n=== PERFORMANCE ===")
    for key in (
        "precision", "recall", "specificity",
        "f1", "balanced_accuracy", "mcc"
    ):
        print(f"{key:20s}: {result[key]:.4f}")

    print("\n=== CLONE RECALL ===")
    for group in ("clone1", "clone2", "clone3"):
        print(
            f"{group}: n={result[f'{group}_n']}, "
            f"recall={result[f'{group}_recall']}"
        )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
