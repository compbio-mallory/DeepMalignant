#!/usr/bin/env python3
"""
R3 Q8: Fixed-clustering CNA-burden/GMM sensitivity.

Perturb one DNA-defined malignant clone at a time.
Keep all 1201 original cells and Leiden clusters fixed.
Recalculate CNA burden and independently refit the original GMM.

No retraining, no modification of original outputs.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
)

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
REV = ROOT / "gr_revision1"

BASE = REV / "results/gse185269"
PREFIX = BASE / "deepmalignant/run_public_var002"

OUT = REV / "results/sensitivity_gse185269/cna_gmm_v1"
OUT.mkdir(parents=True, exist_ok=True)

TAG = "autocall2_centerNone_v1"

PERCELL = Path(f"{PREFIX}.{TAG}.per_cell.tsv")
CLUSTER_SCORES = Path(
    f"{PREFIX}.{TAG}.cluster_scores.tsv"
)
TUMOR_CLUSTERS = Path(
    f"{PREFIX}.{TAG}.tumor_clusters.txt"
)
META = Path(f"{PREFIX}.{TAG}.meta.json")

ANNOTATION = (
    REV / "data/orthogonal_validation/GSE185269"
    / "original_geo"
    / "GSE185269_scONEseq_GBM_sample_annotation.csv.gz"
)

FROZEN = (
    BASE / "evaluation/GSE185269_predictions_frozen.tsv"
)

ALPHAS = [1.0, 0.75, 0.50, 0.25, 0.10, 0.0]
CLONES = [
    "GBM clone 1",
    "GBM clone 2",
    "GBM clone 3",
]

EXPECTED_COUNTS = {
    "Normal cell": 450,
    "GBM clone 1": 15,
    "GBM clone 2": 17,
    "GBM clone 3": 361,
}

# ------------------------------------------------
# 1. Load and verify original experiment
# ------------------------------------------------

print("\n=== ORIGINAL BASELINE ===")

original_meta = json.loads(META.read_text())

assert original_meta["aligned_cells_used"] == 1201
assert original_meta["cna_segments"] == 12167
assert original_meta["refined"] is False

args = original_meta["args"]

assert args["center_mode"] == "none"
assert args["cna_burden_mode"] == "mean_abs"
assert args["cluster_stat"] == "median"
assert args["log1p_cna"] is True
assert args["tumor_posterior_thr"] == 0.5
assert args["seed"] == 42

cells = pd.read_csv(PERCELL, sep="\t")

assert list(cells.columns) == [
    "cell_name", "cluster", "cna_burden"
]
assert len(cells) == 1201
assert cells["cell_name"].is_unique
assert cells["cluster"].nunique() == 17

cells["cluster"] = cells["cluster"].astype(int)

original_scores = pd.read_csv(
    CLUSTER_SCORES, sep="\t"
)

original_tumor_clusters = {
    int(x.strip())
    for x in TUMOR_CLUSTERS.read_text().splitlines()
    if x.strip()
}

print("Cells:", len(cells))
print("Clusters:", cells["cluster"].nunique())
print("Original tumor clusters:",
      sorted(original_tumor_clusters))

# ------------------------------------------------
# 2. Match independent DNA-derived labels
# ------------------------------------------------

ann = pd.read_csv(ANNOTATION)

assert ann["cellid"].is_unique

ann = ann.rename(
    columns={"cellid": "cell_name"}
)

ann = ann[["cell_name", "Clone_type"]]

cells = cells.merge(
    ann,
    on="cell_name",
    how="left",
    validate="one_to_one",
)

valid = ["Normal cell"] + CLONES

observed = (
    cells["Clone_type"]
    .value_counts()
    .to_dict()
)

assert observed == EXPECTED_COUNTS, (
    f"DNA label counts mismatch: {observed}"
)

print("\n=== DNA ANNOTATIONS ===")
print(cells["Clone_type"].value_counts(dropna=False))

# Keep all 1201 cells in GMM fitting.
# Only DNA-annotated cells are used for evaluation.

evaluation_mask = cells["Clone_type"].isin(valid)

assert evaluation_mask.sum() == 843

# ------------------------------------------------
# 3. Original GMM, fitted to cluster median burden
# ------------------------------------------------

def fit_gmm(percell_burden):

    temp = pd.DataFrame({
        "cluster": cells["cluster"].to_numpy(),
        "burden": percell_burden,
    })

    scores = (
        temp.groupby("cluster")["burden"]
        .median()
        .reset_index()
        .rename(columns={"burden": "score"})
        .sort_values("cluster")
        .reset_index(drop=True)
    )

    x = scores["score"].to_numpy(
        dtype=np.float64
    ).reshape(-1, 1)

    gmm = GaussianMixture(
        n_components=2,
        covariance_type="full",
        random_state=42,
    )

    gmm.fit(x)

    means = gmm.means_.reshape(-1)

    # Exact original tumor-component selection rule.
    tumor_component = int(np.argmax(means))

    posterior = gmm.predict_proba(x)[
        :, tumor_component
    ]

    scores["tumor_posterior"] = posterior
    scores["predicted_malignant"] = (
        posterior >= 0.5
    ).astype(int)

    tumor_clusters = set(
        scores.loc[
            scores["predicted_malignant"] == 1,
            "cluster"
        ].astype(int)
    )

    return scores, tumor_clusters, means

# ------------------------------------------------
# 4. Evaluate a condition against DNA labels
# ------------------------------------------------

def evaluate_condition(
    clone, alpha, burden,
    scores, tumor_clusters, means,
    baseline_tumor_clusters,
):

    predicted = (
        cells["cluster"]
        .isin(tumor_clusters)
        .astype(int)
    )

    evaluable = cells.loc[evaluation_mask].copy()

    evaluable["predicted_malignant"] = (
        predicted.loc[evaluation_mask].to_numpy()
    )

    y_true = (
        evaluable["Clone_type"] != "Normal cell"
    ).astype(int).to_numpy()

    y_pred = evaluable[
        "predicted_malignant"
    ].to_numpy(dtype=int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    row = {
        "target_clone": clone,
        "alpha": alpha,
        "n_evaluable": len(evaluable),
        "n_pred_malignant_all": int(predicted.sum()),
        "n_tumor_clusters": len(tumor_clusters),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "specificity": tn / (tn + fp),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "gmm_mean_low": float(np.min(means)),
        "gmm_mean_high": float(np.max(means)),
        "clusters_tumor_to_normal": ",".join(
            map(str, sorted(
                baseline_tumor_clusters - tumor_clusters
            ))
        ),
        "clusters_normal_to_tumor": ",".join(
            map(str, sorted(
                tumor_clusters - baseline_tumor_clusters
            ))
        ),
    }

    for c in CLONES:
        sub = evaluable[
            evaluable["Clone_type"] == c
        ]
        column = c.replace("GBM clone ", "clone")
        row[f"{column}_recall"] = (
            sub["predicted_malignant"].mean()
        )

    return row

# ------------------------------------------------
# 5. Reproduce the unmodified baseline FIRST
# ------------------------------------------------

original_burden = cells[
    "cna_burden"
].to_numpy(dtype=np.float64)

baseline_scores, baseline_tumor, baseline_means = (
    fit_gmm(original_burden)
)

assert baseline_tumor == original_tumor_clusters, (
    "Baseline GMM does not reproduce original "
    "tumor clusters. Stop before perturbations."
)

merged_scores = baseline_scores.merge(
    original_scores[["cluster", "score"]],
    on="cluster",
    suffixes=("_recomputed", "_original"),
    validate="one_to_one",
)

assert np.allclose(
    merged_scores["score_recomputed"],
    merged_scores["score_original"],
    rtol=1e-8,
    atol=1e-10,
), "Baseline cluster burdens do not match!"

baseline_pred = (
    cells["cluster"]
    .isin(baseline_tumor)
    .astype(int)
)

assert baseline_pred.sum() == 526, (
    "Baseline malignant count does not match "
    "original DNA-validation experiment."
)

# Compare to the separately frozen original predictions.
frozen = pd.read_csv(FROZEN, sep="\t")

assert frozen["cell_name"].is_unique
assert len(frozen) == 1201

comparison = cells[["cell_name"]].copy()

comparison["recomputed"] = (
    baseline_pred.to_numpy()
)

comparison = comparison.merge(
    frozen[["cell_name", "predicted_malignant"]],
    on="cell_name",
    how="left",
    validate="one_to_one",
)

assert comparison["predicted_malignant"].notna().all()

assert np.array_equal(
    comparison["recomputed"].to_numpy(dtype=int),
    comparison["predicted_malignant"].to_numpy(
        dtype=int
    ),
), "Baseline predictions differ from frozen predictions!"

print("Baseline tumor clusters reproduced.")
print("Baseline malignant predictions: 526 / 1201")
print("Frozen predictions: exact agreement.")

baseline_eval = evaluate_condition(
    "unmodified",
    1.0,
    original_burden,
    baseline_scores,
    baseline_tumor,
    baseline_means,
    baseline_tumor,
)

print("Baseline F1:", round(
    baseline_eval["f1"], 4
))
print("Baseline recall:", round(
    baseline_eval["recall"], 4
))

assert np.isclose(
    baseline_eval["f1"], 0.9229,
    atol=0.0001,
), "Baseline DNA-validation F1 mismatch!"

# ------------------------------------------------
# 6. Run 18 clone-specific perturbations
# ------------------------------------------------

print("\n=== RUNNING CNA SENSITIVITY ===")

results = []
cluster_results = []

for clone in CLONES:

    target = (
        cells["Clone_type"].to_numpy() == clone
    )

    print(f"\nTarget: {clone}")
    print("Cells perturbed:", int(target.sum()))

    for alpha in ALPHAS:

        # Original saved burden:
        # b = log1p(mean(abs(CNA))).
        #
        # For alpha >= 0:
        # b(alpha) = log1p(alpha * expm1(b)).
        #
        # This is mathematically equivalent to uniformly
        # scaling the CNA deviations before calculating
        # mean absolute CNA burden.

        perturbed = original_burden.copy()

        perturbed[target] = np.log1p(
            alpha * np.expm1(
                original_burden[target]
            )
        )

        scores, tumor_clusters, means = fit_gmm(
            perturbed
        )

        result = evaluate_condition(
            clone,
            alpha,
            perturbed,
            scores,
            tumor_clusters,
            means,
            baseline_tumor,
        )

        results.append(result)

        scores = scores.copy()
        scores["target_clone"] = clone
        scores["alpha"] = alpha

        cluster_results.append(scores)

        print(
            f"alpha={alpha:4.2f} "
            f"F1={result['f1']:.4f} "
            f"target_recall="
            f"{result[clone.replace('GBM clone ', 'clone') + '_recall']:.4f} "
            f"tumor_clusters={len(tumor_clusters)}"
        )

# ------------------------------------------------
# 7. Save tables
# ------------------------------------------------

result_df = pd.DataFrame(results)

cluster_df = pd.concat(
    cluster_results,
    ignore_index=True,
)

assert len(result_df) == 18

result_path = OUT / "near_diploid_gmm_metrics.tsv"
cluster_path = OUT / "near_diploid_gmm_cluster_scores.tsv"

result_df.to_csv(
    result_path,
    sep="\t",
    index=False,
    float_format="%.10g",
)

cluster_df.to_csv(
    cluster_path,
    sep="\t",
    index=False,
    float_format="%.10g",
)

# Baseline cluster composition by DNA group
composition = pd.crosstab(
    cells["cluster"],
    cells["Clone_type"].fillna("Unannotated"),
)

composition["total_cells"] = (
    cells.groupby("cluster").size()
)

composition["baseline_tumor_call"] = (
    composition.index.isin(baseline_tumor)
).astype(int)

composition.to_csv(
    OUT / "baseline_cluster_composition.tsv",
    sep="\t",
)

metadata = {
    "experiment": "R3 Q8 near-normal CNA GMM sensitivity",
    "mode": "fixed_clustering",
    "n_model_cells": len(cells),
    "n_dna_evaluable": int(evaluation_mask.sum()),
    "n_clusters": int(cells["cluster"].nunique()),
    "target_clones": CLONES,
    "scaling_factors": ALPHAS,
    "n_conditions": len(results),
    "original_cna_segments": 12167,
    "original_center_mode": "none",
    "original_burden_mode": "mean_abs",
    "original_cluster_stat": "median",
    "original_log1p": True,
    "gmm_seed": 42,
    "gmm_tumor_posterior_threshold": 0.5,
    "original_baseline_reproduced": True,
    "frozen_predictions_exact_match": True,
    "original_refinement": False,
    "retraining": False,
    "interpretation": (
        "Controlled scaling of RNA-inferred CNA deviations; "
        "not a simulation of absolute DNA ploidy."
    ),
}

(OUT / "experiment_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n=== EXPERIMENT COMPLETED ===")
print("Conditions:", len(result_df))
print("Metrics:", result_path)
print("Cluster scores:", cluster_path)
print("Cluster composition:",
      OUT / "baseline_cluster_composition.tsv")
