#!/usr/bin/env python3

import hashlib
import json
from pathlib import Path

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
)

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
REV = ROOT / "gr_revision1"
BASE = REV / "results/gse185269"
OUT = BASE / "evaluation"
OUT.mkdir(parents=True, exist_ok=True)

PRED = OUT / "GSE185269_predictions_frozen.tsv"
MANIFEST = OUT / "GSE185269_prediction_manifest.json"
CELLS = BASE / "inputs/GSE185269_Cells.csv"

ANNOTATION = (
    REV / "data/orthogonal_validation/GSE185269"
    / "original_geo"
    / "GSE185269_scONEseq_GBM_sample_annotation.csv.gz"
)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

# --------------------------------------------
# 1. Verify predictions were frozen
# --------------------------------------------
manifest = json.loads(MANIFEST.read_text())
expected_hash = manifest["prediction_sha256"]
actual_hash = sha256(PRED)

assert actual_hash == expected_hash, (
    "Frozen prediction checksum mismatch!"
)

print("=== FROZEN PREDICTIONS VERIFIED ===")
print("SHA256:", actual_hash)

pred = pd.read_csv(PRED, sep="\t")

assert pred["cell_name"].is_unique
assert len(pred) == 1201
assert set(pred["predicted_malignant"]) == {0, 1}
assert pred["predicted_malignant"].sum() == 526

# --------------------------------------------
# 2. Establish the RNA evaluation population
# --------------------------------------------
rna = pd.read_csv(CELLS, usecols=["cell_name"])

assert len(rna) == 1210
assert rna["cell_name"].is_unique

ann = pd.read_csv(ANNOTATION)

assert ann["cellid"].is_unique
assert ann["cellid"].notna().all()

ann = ann.rename(columns={"cellid": "cell_name"})

valid_labels = [
    "Normal cell",
    "GBM clone 1",
    "GBM clone 2",
    "GBM clone 3",
]

# Preserve original RNA population, not
# the larger 1422-row annotation table.
full = rna.merge(
    ann[["cell_name", "Clone_type", "Batch", "Neftel_type"]],
    on="cell_name",
    how="left",
    validate="one_to_one",
    indicator="_annotation_merge",
)

assert len(full) == 1210

unknown = (
    full["Clone_type"].dropna()
    .loc[lambda s: ~s.isin(valid_labels)]
    .unique()
    .tolist()
)

assert not unknown, f"Unexpected Clone_type: {unknown}"

full["has_dna_label"] = full["Clone_type"].isin(valid_labels)

print("\n=== RNA/DNA REFERENCE POPULATION ===")
print("RNA cells:", len(full))
print("DNA-defined cells:", full["has_dna_label"].sum())
print("Unlabeled RNA cells:", (~full["has_dna_label"]).sum())
print(full["Clone_type"].value_counts(dropna=False))

# Original independently established reference counts.
expected_counts = {
    "Normal cell": 450,
    "GBM clone 1": 15,
    "GBM clone 2": 17,
    "GBM clone 3": 361,
}
observed = full["Clone_type"].value_counts().to_dict()

assert observed == expected_counts, (
    f"Reference population mismatch: {observed}"
)

# --------------------------------------------
# 3. Join frozen predictions
# --------------------------------------------
full = full.merge(
    pred[[
        "cell_name",
        "cluster",
        "cna_burden",
        "predicted_malignant",
    ]],
    on="cell_name",
    how="left",
    validate="one_to_one",
)

full["has_prediction"] = full["predicted_malignant"].notna()

assert int(full["has_prediction"].sum()) == 1201
assert int((~full["has_prediction"]).sum()) == 9

labeled = full.loc[full["has_dna_label"]].copy()
evaluable = labeled.loc[labeled["has_prediction"]].copy()

full["dna_malignant"] = np.where(
    full["Clone_type"].isna(),
    np.nan,
    (full["Clone_type"] != "Normal cell").astype(float),
)

labeled["dna_malignant"] = (
    labeled["Clone_type"] != "Normal cell"
).astype(int)

evaluable["dna_malignant"] = (
    evaluable["Clone_type"] != "Normal cell"
).astype(int)

evaluable["predicted_malignant"] = (
    evaluable["predicted_malignant"].astype(int)
)

print("\n=== COVERAGE ===")
print("DNA-labeled RNA cells:", len(labeled))
print("Evaluable:", len(evaluable))
print("Excluded:", len(labeled) - len(evaluable))
print("Coverage:", f"{len(evaluable)/len(labeled):.4f}")

# --------------------------------------------
# 4. Overall binary classification
# --------------------------------------------
y_true = evaluable["dna_malignant"].to_numpy()
y_pred = evaluable["predicted_malignant"].to_numpy()

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

metrics = {
    "n_rna": int(len(full)),
    "n_dna_labeled": int(len(labeled)),
    "n_evaluable": int(len(evaluable)),
    "n_dna_labeled_excluded": int(
        len(labeled) - len(evaluable)
    ),
    "coverage": float(len(evaluable) / len(labeled)),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp),
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "precision": float(precision_score(
        y_true, y_pred, zero_division=0
    )),
    "recall": float(recall_score(
        y_true, y_pred, zero_division=0
    )),
    "specificity": float(tn / (tn + fp))
        if tn + fp else None,
    "f1": float(f1_score(
        y_true, y_pred, zero_division=0
    )),
    "balanced_accuracy": float(
        balanced_accuracy_score(y_true, y_pred)
    ),
    "mcc": float(
        matthews_corrcoef(y_true, y_pred)
    ),
}

print("\n=== CONFUSION MATRIX ===")
print("                 Pred normal  Pred malignant")
print(f"DNA normal       {tn:10d}  {fp:14d}")
print(f"DNA malignant    {fn:10d}  {tp:14d}")

print("\n=== OVERALL METRICS ===")
for k, v in metrics.items():
    print(f"{k}: {v}")

# --------------------------------------------
# 5. Per-clone performance and coverage
# --------------------------------------------
rows = []

for clone in valid_labels:
    sub = labeled.loc[labeled["Clone_type"] == clone]
    sub_eval = sub.loc[sub["has_prediction"]]

    n_total = len(sub)
    n_evaluable = len(sub_eval)
    n_excluded = n_total - n_evaluable

    n_pred_malignant = int(
        (sub_eval["predicted_malignant"] == 1).sum()
    )
    n_pred_normal = int(
        (sub_eval["predicted_malignant"] == 0).sum()
    )

    rows.append({
        "dna_group": clone,
        "n_total": n_total,
        "n_evaluable": n_evaluable,
        "n_excluded": n_excluded,
        "coverage": (
            n_evaluable / n_total if n_total else np.nan
        ),
        "predicted_malignant": n_pred_malignant,
        "predicted_normal": n_pred_normal,
        "malignant_call_rate_evaluable": (
            n_pred_malignant / n_evaluable
            if n_evaluable else np.nan
        ),
        "malignant_detection_rate_all": (
            n_pred_malignant / n_total
            if n_total else np.nan
        ),
    })

clone_df = pd.DataFrame(rows)

print("\n=== DNA-DEFINED GROUP PERFORMANCE ===")
print(clone_df.to_string(index=False))

# For GBM clones, malignant_call_rate_evaluable = recall.
# For normal cells, 1 - malignant_call_rate = specificity.
# malignant_detection_rate_all counts exclusions as not detected.

# --------------------------------------------
# 6. Batch-level diagnostic
# --------------------------------------------
batch_rows = []

for batch, sub in labeled.groupby("Batch", dropna=False):
    ev = sub.loc[sub["has_prediction"]]

    row = {
        "Batch": str(batch),
        "n_dna_labeled": len(sub),
        "n_evaluable": len(ev),
        "coverage": len(ev) / len(sub),
    }

    if len(ev) and ev["dna_malignant"].nunique() == 2:
        yt = ev["dna_malignant"].astype(int)
        yp = ev["predicted_malignant"].astype(int)

        row["accuracy"] = accuracy_score(yt, yp)
        row["balanced_accuracy"] = balanced_accuracy_score(
            yt, yp
        )
    else:
        row["accuracy"] = np.nan
        row["balanced_accuracy"] = np.nan

    batch_rows.append(row)

batch_df = pd.DataFrame(batch_rows)

print("\n=== BATCH SUMMARY ===")
print(batch_df.to_string(index=False))

# --------------------------------------------
# 7. Save without changing frozen predictions
# --------------------------------------------
full.to_csv(
    OUT / "GSE185269_dna_join_all_rna_cells.tsv",
    sep="\t",
    index=False,
)

evaluable.to_csv(
    OUT / "GSE185269_dna_evaluable_cells.tsv",
    sep="\t",
    index=False,
)

clone_df.to_csv(
    OUT / "GSE185269_dna_clone_metrics.tsv",
    sep="\t",
    index=False,
)

batch_df.to_csv(
    OUT / "GSE185269_dna_batch_metrics.tsv",
    sep="\t",
    index=False,
)

with open(OUT / "GSE185269_dna_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
    f.write("\n")

# Confirm original predictions are unchanged.
assert sha256(PRED) == expected_hash

print("\n=== OUTPUTS SAVED ===")
print("Evaluation directory:", OUT)
print("Frozen predictions unchanged: PASS")
print("\nINDEPENDENT DNA EVALUATION COMPLETE")
