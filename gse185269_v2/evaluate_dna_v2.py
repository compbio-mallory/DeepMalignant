#!/usr/bin/env python3
"""DeepMalignant v2 on GSE185269: freeze predictions (no labels), then evaluate vs DNA-derived labels.

Usage: evaluate_dna_v2.py --prefix PFX --tag TAG --outdir OUTDIR
Same evaluation population and metrics as evaluate_dna_ground_truth.py.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score,
                             balanced_accuracy_score, matthews_corrcoef)

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
REV = ROOT / "gr_revision1"
CELLS = REV / "results/gse185269/inputs/GSE185269_Cells.csv"
ANNOTATION = REV / "data/orthogonal_validation/GSE185269/original_geo/GSE185269_scONEseq_GBM_sample_annotation.csv.gz"
VALID = ["Normal cell", "GBM clone 1", "GBM clone 2", "GBM clone 3"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--prefix", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--outdir", required=True)
a = ap.parse_args()
OUT = Path(a.outdir); OUT.mkdir(parents=True, exist_ok=True)
pfx = a.prefix

# 1) Freeze predictions (no DNA labels touched)
meta_path = Path(f"{pfx}.{a.tag}.meta.json")
percell_path = Path(f"{pfx}.{a.tag}.per_cell.tsv")
cells_path = Path(f"{pfx}.cells.txt")
meta = json.loads(meta_path.read_text())
tumor_clusters = set(int(x) for x in meta["tumor_clusters"])
pc = pd.read_csv(percell_path, sep="\t")
assert {"cell_name", "cluster", "cna_burden"}.issubset(pc.columns)
assert len(pc) == 1201 and pc["cell_name"].is_unique
cell_order = [l.strip() for l in cells_path.read_text().splitlines() if l.strip()]
assert pc["cell_name"].tolist() == cell_order
pred = pc[["cell_name", "cluster", "cna_burden"]].copy()
pred["predicted_malignant"] = pred["cluster"].astype(int).isin(tumor_clusters).astype(int)
PRED = OUT / "GSE185269_predictions_frozen.tsv"
pred.to_csv(PRED, sep="\t", index=False)
manifest = {"prefix": pfx, "tag": a.tag, "predictions_frozen_before_DNA_evaluation": True,
            "cells_with_predictions": len(pred), "predicted_malignant": int(pred.predicted_malignant.sum()),
            "tumor_clusters": sorted(tumor_clusters), "prediction_sha256": sha256(PRED),
            "source_files_sha256": {str(p): sha256(p) for p in (percell_path, meta_path, cells_path)}}
(OUT / "GSE185269_prediction_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
frozen_hash = manifest["prediction_sha256"]

# 2) Evaluate against DNA-derived labels
rna = pd.read_csv(CELLS, usecols=["cell_name"]); assert len(rna) == 1210
ann = pd.read_csv(ANNOTATION).rename(columns={"cellid": "cell_name"}); assert ann["cell_name"].is_unique
full = rna.merge(ann[["cell_name", "Clone_type", "Batch"]], on="cell_name", how="left", validate="one_to_one")
full["has_dna_label"] = full["Clone_type"].isin(VALID)
assert full["Clone_type"].value_counts().to_dict() == {"Normal cell": 450, "GBM clone 1": 15, "GBM clone 2": 17, "GBM clone 3": 361}
full = full.merge(pred[["cell_name", "cluster", "cna_burden", "predicted_malignant"]], on="cell_name", how="left", validate="one_to_one")
full["has_prediction"] = full["predicted_malignant"].notna()
assert int(full["has_prediction"].sum()) == 1201
labeled = full[full["has_dna_label"]].copy()
ev = labeled[labeled["has_prediction"]].copy()
ev["dna_malignant"] = (ev["Clone_type"] != "Normal cell").astype(int)
ev["predicted_malignant"] = ev["predicted_malignant"].astype(int)
y, p = ev["dna_malignant"].to_numpy(), ev["predicted_malignant"].to_numpy()
tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
metrics = {"n_dna_labeled": len(labeled), "n_evaluable": len(ev), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
           "accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
           "recall": recall_score(y, p, zero_division=0), "specificity": tn / (tn + fp) if tn + fp else None,
           "f1": f1_score(y, p, zero_division=0), "balanced_accuracy": balanced_accuracy_score(y, p),
           "mcc": matthews_corrcoef(y, p)}
metrics = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in metrics.items()}
rows = []
for clone in VALID:
    sub = labeled[labeled["Clone_type"] == clone]; se = sub[sub["has_prediction"]]
    npm = int((se["predicted_malignant"] == 1).sum())
    rows.append({"dna_group": clone, "n_total": len(sub), "n_evaluable": len(se), "predicted_malignant": npm,
                 "malignant_call_rate_evaluable": npm / len(se) if len(se) else np.nan})
clone_df = pd.DataFrame(rows)
(OUT / "GSE185269_dna_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
clone_df.to_csv(OUT / "GSE185269_dna_clone_metrics.tsv", sep="\t", index=False)
ev.to_csv(OUT / "GSE185269_dna_evaluable_cells.tsv", sep="\t", index=False)
assert sha256(PRED) == frozen_hash
print(f"=== {pfx} ===\nTN={tn} FP={fp} FN={fn} TP={tp}")
print(" ".join(f"{k}={metrics[k]:.4f}" for k in ("precision", "recall", "f1", "specificity", "balanced_accuracy", "mcc")))
print(clone_df.to_string(index=False))
