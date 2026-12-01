#!/usr/bin/env python3

from pathlib import Path
from itertools import combinations
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score,
)

REV = Path("/gpfs/research/fangroup/pb25e/malignant/gr_revision1")
BASE = REV / "results/gse185269"
WORK = REV / "results/sensitivity_cna_methods/gse185269"
OUT = WORK / "evaluation"
OUT.mkdir(parents=True, exist_ok=True)

FROZEN = BASE / "evaluation/GSE185269_predictions_frozen.tsv"
MANIFEST = BASE / "evaluation/GSE185269_prediction_manifest.json"
CELLS = BASE / "inputs/GSE185269_Cells.csv"

ANNOTATION = (
    REV / "data/orthogonal_validation/GSE185269"
    / "original_geo/GSE185269_scONEseq_GBM_sample_annotation.csv.gz"
)

METHODS = ["CopyKAT", "infercna", "inferCNVpy"]

VALID_LABELS = [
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
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------
# 1. Verify and load frozen CopyKAT predictions
# ------------------------------------------------
manifest = json.loads(MANIFEST.read_text())

assert sha256(FROZEN) == manifest["prediction_sha256"], (
    "CopyKAT frozen prediction checksum mismatch"
)

baseline = pd.read_csv(FROZEN, sep="\t")

assert baseline["cell_name"].is_unique
assert len(baseline) == 1201
assert baseline["predicted_malignant"].isin([0, 1]).all()
assert int(baseline["predicted_malignant"].sum()) == 526

print("=== FROZEN COPYKAT VERIFIED ===")
print("Cells:", len(baseline))
print("Predicted malignant:", int(baseline["predicted_malignant"].sum()))
print("SHA256:", sha256(FROZEN))

predictions = {
    "CopyKAT": baseline[
        ["cell_name", "predicted_malignant"]
    ].copy()
}


# ------------------------------------------------
# 2. Read alternative calls without using DNA labels
# ------------------------------------------------
for method, directory in [
    ("infercna", "infercna"),
    ("inferCNVpy", "infercnvpy"),
]:

    prefix = (
        WORK / "deepmalignant" / directory
        / "run_public_top209"
    )

    cells = pd.read_csv(
        str(prefix) + ".per_cell.tsv",
        sep="\t"
    )

    with open(str(prefix) + ".tumor_clusters.txt") as f:
        tumor_clusters = {
            int(line.strip())
            for line in f
            if line.strip()
        }

    assert cells["cell_name"].is_unique
    assert len(cells) == 1201
    assert set(cells["cell_name"]) == set(baseline["cell_name"])

    cells["predicted_malignant"] = (
        cells["cluster"].astype(int)
        .isin(tumor_clusters)
        .astype(int)
    )

    assert tumor_clusters.issubset(
        set(cells["cluster"].astype(int))
    )

    predictions[method] = cells[
        ["cell_name", "predicted_malignant"]
    ].copy()

    print(f"\n=== {method} ===")
    print("Tumor clusters:", sorted(tumor_clusters))
    print("Predicted malignant:",
          int(cells["predicted_malignant"].sum()))
    print("Predicted normal:",
          int((cells["predicted_malignant"] == 0).sum()))


# ------------------------------------------------
# 3. Establish identical DNA evaluation population
# ------------------------------------------------
rna = pd.read_csv(CELLS, usecols=["cell_name"])
ann = pd.read_csv(ANNOTATION)

assert len(rna) == 1210
assert rna["cell_name"].is_unique
assert ann["cellid"].is_unique

ann = ann.rename(columns={"cellid": "cell_name"})

full = rna.merge(
    ann[["cell_name", "Clone_type", "Batch", "Neftel_type"]],
    on="cell_name",
    how="left",
    validate="one_to_one"
)

assert len(full) == 1210

unknown = set(full["Clone_type"].dropna()) - set(VALID_LABELS)
assert not unknown, f"Unknown DNA labels: {unknown}"

full["has_dna_label"] = full["Clone_type"].isin(VALID_LABELS)

labeled = full.loc[full["has_dna_label"]].copy()

assert len(labeled) == 843
assert labeled["Clone_type"].value_counts().to_dict() == EXPECTED

for method in METHODS:

    col = method + "_pred"

    p = predictions[method].rename(
        columns={"predicted_malignant": col}
    )

    full = full.merge(
        p, on="cell_name",
        how="left",
        validate="one_to_one"
    )

    assert full[col].notna().sum() == 1201


# All methods must have exactly the same evaluable cells
pred_cols = [m + "_pred" for m in METHODS]

any_pred = full[pred_cols].notna().any(axis=1)
all_pred = full[pred_cols].notna().all(axis=1)

assert (any_pred == all_pred).all(), (
    "Methods have different prediction coverage"
)

evaluable = full.loc[
    full["has_dna_label"] & all_pred
].copy()

assert len(evaluable) > 0

evaluable["dna_malignant"] = (
    evaluable["Clone_type"] != "Normal cell"
).astype(int)

print("\n=== DNA EVALUATION POPULATION ===")
print("DNA labeled:", len(labeled))
print("Evaluable:", len(evaluable))
print("Excluded:", len(labeled) - len(evaluable))
print("Coverage:", len(evaluable) / len(labeled))
print(evaluable["Clone_type"].value_counts().to_string())


# ------------------------------------------------
# 4. Overall binary classification
# ------------------------------------------------
rows = []
clone_rows = []

y_true = evaluable["dna_malignant"].to_numpy(dtype=int)

for method in METHODS:

    col = method + "_pred"
    y_pred = evaluable[col].to_numpy(dtype=int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    result = {
        "method": method,
        "n_dna_labeled": len(labeled),
        "n_evaluable": len(evaluable),
        "n_excluded": len(labeled) - len(evaluable),
        "coverage": len(evaluable) / len(labeled),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "specificity": (
            tn / (tn + fp) if tn + fp else np.nan
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "predicted_malignant_all_1201": int(
            full[col].sum()
        ),
        "predicted_malignant_evaluable": int(
            y_pred.sum()
        ),
    }

    rows.append(result)

    for clone in VALID_LABELS:

        sub = evaluable[
            evaluable["Clone_type"] == clone
        ]

        total = int((labeled["Clone_type"] == clone).sum())
        n = len(sub)
        detected = int(sub[col].sum())

        clone_rows.append({
            "method": method,
            "dna_group": clone,
            "n_total": total,
            "n_evaluable": n,
            "n_excluded": total - n,
            "predicted_malignant": detected,
            "predicted_normal": n - detected,
            "malignant_call_rate_evaluable": (
                detected / n if n else np.nan
            ),
            "malignant_detection_rate_all": (
                detected / total if total else np.nan
            ),
        })


# ------------------------------------------------
# 5. Pairwise prediction agreement
# ------------------------------------------------
agreement_rows = []

for a, b in combinations(METHODS, 2):

    ca = a + "_pred"
    cb = b + "_pred"

    for population, sub in [
        ("all_1201", full.loc[all_pred]),
        ("dna_evaluable", evaluable),
    ]:

        pa = sub[ca].to_numpy(dtype=int)
        pb = sub[cb].to_numpy(dtype=int)

        both_malignant = int(
            ((pa == 1) & (pb == 1)).sum()
        )
        either_malignant = int(
            ((pa == 1) | (pb == 1)).sum()
        )

        agreement_rows.append({
            "method_a": a,
            "method_b": b,
            "population": population,
            "n_cells": len(sub),
            "agreement": float(np.mean(pa == pb)),
            "disagreements": int(np.sum(pa != pb)),
            "cohen_kappa": cohen_kappa_score(pa, pb),
            "both_malignant": both_malignant,
            "malignant_jaccard": (
                both_malignant / either_malignant
                if either_malignant else np.nan
            ),
        })


# ------------------------------------------------
# 6. Save results, not original baseline files
# ------------------------------------------------
metrics = pd.DataFrame(rows)
clone_metrics = pd.DataFrame(clone_rows)
agreement = pd.DataFrame(agreement_rows)

metrics.to_csv(
    OUT / "three_method_dna_metrics.tsv",
    sep="\t", index=False
)

clone_metrics.to_csv(
    OUT / "three_method_clone_metrics.tsv",
    sep="\t", index=False
)

agreement.to_csv(
    OUT / "three_method_prediction_agreement.tsv",
    sep="\t", index=False
)

full.to_csv(
    OUT / "three_method_all_rna_cells.tsv",
    sep="\t", index=False
)

evaluable.to_csv(
    OUT / "three_method_dna_evaluable_cells.tsv",
    sep="\t", index=False
)

with open(OUT / "evaluation_provenance.json", "w") as f:
    json.dump({
        "dna_reference": str(ANNOTATION),
        "frozen_copykat_file": str(FROZEN),
        "frozen_copykat_sha256": sha256(FROZEN),
        "dna_labels_used_for_cluster_selection": False,
        "methods": METHODS,
        "n_dna_labeled": len(labeled),
        "n_evaluable": len(evaluable),
    }, f, indent=2)


print("\n=== OVERALL DNA VALIDATION ===")
print(metrics[
    [
        "method", "n_evaluable",
        "TN", "FP", "FN", "TP",
        "accuracy", "precision",
        "recall", "specificity", "f1"
    ]
].round(4).to_string(index=False))

print("\n=== DNA CLONE VALIDATION ===")
print(clone_metrics[
    [
        "method",
        "dna_group",
        "n_evaluable",
        "predicted_malignant",
        "malignant_call_rate_evaluable"
    ]
].round(4).to_string(index=False))

print("\n=== PREDICTION AGREEMENT ===")
print(agreement.round(4).to_string(index=False))

print("\n=== EVALUATION COMPLETE ===")
print("Output directory:", OUT)
