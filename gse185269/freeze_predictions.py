#!/usr/bin/env python3

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
BASE = ROOT / "gr_revision1/results/gse185269"

PFX = BASE / "deepmalignant/run_public_var002"
OUT = BASE / "evaluation"

OUT.mkdir(parents=True, exist_ok=True)

percell_path = Path(
    str(PFX) + ".autocall2_centerNone_v1.per_cell.tsv"
)
meta_path = Path(
    str(PFX) + ".autocall2_centerNone_v1.meta.json"
)
cells_path = Path(str(PFX) + ".cells.txt")
graph_path = (
    BASE / "graphs/GSE185269_RNAfeat_CNAedge_var002_k20_p4.npz"
)

pred_path = OUT / "GSE185269_predictions_frozen.tsv"
manifest_path = OUT / "GSE185269_prediction_manifest.json"

# Never overwrite a frozen prediction.
if pred_path.exists() or manifest_path.exists():
    raise SystemExit(
        "Frozen output already exists. Refusing to overwrite."
    )

meta = json.loads(meta_path.read_text())
tumor_clusters = set(int(x) for x in meta["tumor_clusters"])

pc = pd.read_csv(percell_path, sep="\t")
expected_cols = {"cell_name", "cluster", "cna_burden"}

assert expected_cols.issubset(pc.columns)
assert len(pc) == 1201
assert pc["cell_name"].is_unique
assert pc["cluster"].notna().all()
assert pc["cna_burden"].notna().all()

cell_order = [
    line.strip()
    for line in cells_path.read_text().splitlines()
    if line.strip()
]

assert pc["cell_name"].tolist() == cell_order
assert len(cell_order) == 1201

assert tumor_clusters.issubset(
    set(pc["cluster"].astype(int))
)

pred = pc[["cell_name", "cluster", "cna_burden"]].copy()
pred["predicted_malignant"] = (
    pred["cluster"].astype(int).isin(tumor_clusters).astype(int)
)

counts = pred["predicted_malignant"].value_counts()

n_malignant = int(counts.get(1, 0))
n_nonmalignant = int(counts.get(0, 0))

assert n_malignant == 526, n_malignant
assert n_nonmalignant == 675, n_nonmalignant

# Exclusive creation: refuse to replace an existing file.
with pred_path.open("x") as f:
    pred.to_csv(f, sep="\t", index=False)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

manifest = {
    "dataset": "GSE185269_scONEseq_GBM",
    "experiment": "DeepMalignant_CopyKAT_RNA_only",
    "public_github_commit":
        "c72532aa1b9a3b4ef2566007936931389d6b4bca",
    "predictions_frozen_before_DNA_evaluation": True,
    "cells_with_predictions": len(pred),
    "predicted_malignant": n_malignant,
    "predicted_nonmalignant": n_nonmalignant,
    "tumor_clusters": sorted(tumor_clusters),
    "prediction_sha256": sha256(pred_path),
    "source_files_sha256": {
        str(p.relative_to(ROOT)): sha256(p)
        for p in [percell_path, meta_path, cells_path, graph_path]
    },
    "notes": (
        "Predictions produced without DNA labels. "
        "Binary calls derived from saved unsupervised tumor clusters."
    )
}

with manifest_path.open("x") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")

print("=== PREDICTIONS FROZEN ===")
print("Total:", len(pred))
print("Malignant:", n_malignant)
print("Nonmalignant:", n_nonmalignant)
print("Tumor clusters:", sorted(tumor_clusters))
print("SHA256:", manifest["prediction_sha256"])
print("Predictions:", pred_path)
print("Manifest:", manifest_path)
print("\nNo DNA annotations were accessed.")
