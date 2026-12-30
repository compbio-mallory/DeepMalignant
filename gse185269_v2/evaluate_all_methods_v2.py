#!/usr/bin/env python3

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef,
    precision_score, recall_score
)

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
BASE = ROOT / "gr_revision1/results/gse185269"
OUT = BASE / "benchmarks/comparison_v2"
OUT.mkdir(parents=True, exist_ok=True)

METHODS = {
    "DeepMalignant": BASE / "evaluation_v2" / "seed_42",
    "scMalignantFinder": BASE / "benchmarks/scmalignantfinder",
    "Ikarus": BASE / "benchmarks/ikarus",
    "PreCanCell": BASE / "benchmarks/precancell",
    "CopyKAT": BASE / "benchmarks/copykat",
    "CancerFinder": BASE / "benchmarks/cancerfinder",
}

LABELS = [
    "Normal cell",
    "GBM clone 1",
    "GBM clone 2",
    "GBM clone 3",
]

EXPECTED = {
    "Normal cell": 450,
    "GBM clone 1": 15,
    "GBM clone 2": 17,
    "GBM clone 3": 361,
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    ci = binomtest(int(k), int(n)).proportion_ci(
        confidence_level=0.95, method="wilson"
    )
    return (ci.low, ci.high)

# -------------------------------------------------
# Independent genomic ground truth
# -------------------------------------------------
rna = pd.read_csv(BASE / "inputs/GSE185269_Cells.csv")
assert len(rna) == 1210
assert rna.cell_name.is_unique

ann = pd.read_csv(
    ROOT / "gr_revision1/data/orthogonal_validation/"
    "GSE185269/original_geo/"
    "GSE185269_scONEseq_GBM_sample_annotation.csv.gz"
)

assert ann.cellid.is_unique

truth = (
    rna[["cell_name"]]
    .merge(
        ann[["cellid", "Clone_type", "Batch"]].rename(
            columns={"cellid": "cell_name"}
        ),
        on="cell_name",
        how="left",
        validate="one_to_one"
    )
)

truth = truth[truth.Clone_type.isin(LABELS)].copy()

assert len(truth) == 843
assert truth.Clone_type.value_counts().to_dict() == EXPECTED

truth["dna_malignant"] = (
    truth.Clone_type != "Normal cell"
).astype(int)

print("=== INDEPENDENT DNA REFERENCE ===")
print(truth.Clone_type.value_counts().to_string())

overall = []
clone_rows = []
batch_rows = []
confusion_rows = []
coverage_rows = []
merged_predictions = truth.copy()

# -------------------------------------------------
# Evaluate each frozen prediction
# -------------------------------------------------
for method, directory in METHODS.items():

    pred_path = directory / "GSE185269_predictions_frozen.tsv"
    manifest_path = directory / "GSE185269_prediction_manifest.json"

    manifest = json.loads(manifest_path.read_text())

    expected_hash = manifest.get(
        "prediction_sha256",
        manifest.get("predictions_sha256")
    )

    assert expected_hash is not None, method
    assert sha256(pred_path) == expected_hash, (
        f"{method}: checksum verification failed"
    )

    pred = pd.read_csv(pred_path, sep="\t")

    assert pred.cell_name.is_unique, method
    assert set(pred.predicted_malignant.dropna().unique()) <= {0, 1}
    if method == "CopyKAT":
        assert pred.predicted_malignant.isna().sum() == 9
        assert pred.predicted_malignant.notna().sum() == 1201
    else:
        assert pred.predicted_malignant.notna().all()

    expected_n = 1201 if method == "DeepMalignant" else 1210
    assert len(pred) == expected_n, method
    assert set(pred.cell_name).issubset(set(rna.cell_name)), method

    if method != "DeepMalignant":
        assert set(pred.cell_name) == set(rna.cell_name), method

    aligned = truth.merge(
        pred[["cell_name", "predicted_malignant"]],
        on="cell_name",
        how="left",
        validate="one_to_one"
    )

    merged_predictions[method] = aligned.predicted_malignant.to_numpy()

    ev = aligned[
        aligned.predicted_malignant.notna()
    ].copy()

    coverage = len(ev) / len(truth)

    # Each method should cover the same 843 genomic cells.
    assert len(ev) == 843, (
        f"{method}: only {len(ev)} DNA cells evaluable"
    )

    y = ev.dna_malignant.astype(int)
    p = ev.predicted_malignant.astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, p, labels=[0, 1]
    ).ravel()

    precision = precision_score(y, p, zero_division=0)
    recall = recall_score(y, p, zero_division=0)
    specificity = tn / (tn + fp)
    accuracy = accuracy_score(y, p)

    overall.append({
        "method": method,
        "n_predicted_total": len(pred),
        "n_evaluable": len(ev),
        "coverage": coverage,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1_score(y, p, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, p),
        "mcc": matthews_corrcoef(y, p),
    })

    for metric, k, n in (
        ("precision", tp, tp + fp),
        ("recall", tp, tp + fn),
        ("specificity", tn, tn + fp),
        ("accuracy", tp + tn, len(ev)),
    ):
        lo, hi = wilson(k, n)
        coverage_rows.append({
            "method": method,
            "metric": metric,
            "numerator": int(k),
            "denominator": int(n),
            "estimate": k / n if n else np.nan,
            "ci95_lower": lo,
            "ci95_upper": hi,
        })

    for clone in LABELS:
        sub = aligned[aligned.Clone_type == clone]
        valid = sub[sub.predicted_malignant.notna()]
        called = int(valid.predicted_malignant.sum())
        n = len(valid)

        if clone == "Normal cell":
            detected = n - called
            measure = "specificity"
        else:
            detected = called
            measure = "recall"

        lo, hi = wilson(detected, n)

        clone_rows.append({
            "method": method,
            "dna_group": clone,
            "metric": measure,
            "n_reference": len(sub),
            "n_evaluable": n,
            "n_excluded": len(sub) - n,
            "correctly_identified": detected,
            "estimate": detected / n if n else np.nan,
            "ci95_lower": lo,
            "ci95_upper": hi,
        })

    for batch, sub in ev.groupby("Batch"):
        yt = sub.dna_malignant.astype(int)
        yp = sub.predicted_malignant.astype(int)

        batch_rows.append({
            "method": method,
            "batch": batch,
            "n_evaluable": len(sub),
            "accuracy": accuracy_score(yt, yp),
            "balanced_accuracy": (
                balanced_accuracy_score(yt, yp)
                if yt.nunique() == 2 else np.nan
            ),
        })

    confusion_rows.extend([
        {"method": method, "category": "TN", "count": int(tn)},
        {"method": method, "category": "FP", "count": int(fp)},
        {"method": method, "category": "FN", "count": int(fn)},
        {"method": method, "category": "TP", "count": int(tp)},
    ])

    print(
        f"[OK] {method}: "
        f"N={len(ev)}, TP={tp}, FP={fp}, FN={fn}, TN={tn}"
    )

# -------------------------------------------------
# Save the unified benchmark
# -------------------------------------------------
overall_df = pd.DataFrame(overall)
clone_df = pd.DataFrame(clone_rows)
batch_df = pd.DataFrame(batch_rows)
confusion_df = pd.DataFrame(confusion_rows)
ci_df = pd.DataFrame(coverage_rows)

overall_df.to_csv(
    OUT / "GSE185269_all_methods_metrics.tsv",
    sep="\t", index=False
)
clone_df.to_csv(
    OUT / "GSE185269_all_methods_clone_metrics.tsv",
    sep="\t", index=False
)
batch_df.to_csv(
    OUT / "GSE185269_all_methods_batch_metrics.tsv",
    sep="\t", index=False
)
confusion_df.to_csv(
    OUT / "GSE185269_all_methods_confusion.tsv",
    sep="\t", index=False
)
ci_df.to_csv(
    OUT / "GSE185269_all_methods_confidence_intervals.tsv",
    sep="\t", index=False
)
merged_predictions.to_csv(
    OUT / "GSE185269_all_methods_matched_predictions.tsv",
    sep="\t", index=False
)

# Regression check against the locked prior evaluation.
dm = overall_df.set_index("method").loc["DeepMalignant"]
assert (
    int(dm.TN), int(dm.FP), int(dm.FN), int(dm.TP)
) == (449, 1, 55, 338)

print("\n=== CONSOLIDATED BENCHMARK ===")
print(
    overall_df[[
        "method", "n_evaluable", "accuracy",
        "precision", "recall", "specificity",
        "f1", "balanced_accuracy", "mcc"
    ]].round(4).to_string(index=False)
)

print("\n=== CLONE-SPECIFIC RESULTS ===")
print(
    clone_df.pivot(
        index="method",
        columns="dna_group",
        values="estimate"
    ).round(4).to_string()
)

print("\n=== OUTPUT DIRECTORY ===")
print(OUT)
print("\nALL FIVE FROZEN PREDICTIONS VERIFIED")
print("CONSOLIDATED DNA BENCHMARK COMPLETE")
