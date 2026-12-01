#!/usr/bin/env python3

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant/gr_revision1")
BASE = ROOT / "results/sensitivity_cna_methods/gse185269"
OUT = BASE / "filtered"
OUT.mkdir(parents=True, exist_ok=True)

N_FEATURES = 209

baseline = ROOT / (
    "results/gse185269/inputs/"
    "GSE185269_CopyKAT_CNA_var002.csv"
)

# Canonical cells come from the frozen baseline
reference = pd.read_csv(baseline, usecols=[0])
target = reference.iloc[:, 0].astype(str).tolist()

assert len(target) == 1201
assert len(set(target)) == 1201

files = {
    "infercna": BASE / "infercna/GSE185269_infercna_CNA_clean.csv",
    "infercnvpy": BASE / (
        "infercnvpy/GSE185269_infercnvpy_CNA_cells_by_bins.csv"
    )
}

summary = []

for method, path in files.items():

    print(f"\n=== {method} ===", flush=True)

    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)

    assert df.index.is_unique
    assert df.columns.is_unique
    assert set(df.index) == set(target)

    df = df.loc[target]

    X = df.to_numpy(dtype=np.float32)

    assert np.isfinite(X).all()

    variance = np.var(
        X.astype(np.float64),
        axis=0
    )

    assert len(variance) >= N_FEATURES

    # Deterministic tie-breaking by original feature order
    ranked = np.lexsort(
        (np.arange(len(variance)), -variance)
    )

    selected = ranked[:N_FEATURES]

    # Preserve original genomic feature order
    selected = np.sort(selected)

    selected_names = df.columns[selected].tolist()

    filtered = df.iloc[:, selected].copy()
    filtered.insert(0, "cell_name", target)

    output = OUT / f"GSE185269_{method}_top209.csv"

    filtered.to_csv(output, index=False)

    manifest = {
        "method": method,
        "n_cells": len(target),
        "n_original_features": X.shape[1],
        "n_selected_features": N_FEATURES,
        "selection": "top209_variance_across_1201_cells",
        "selection_uses_dna_labels": False,
        "selected_features": selected_names,
        "minimum_selected_variance": float(
            variance[selected].min()
        ),
        "maximum_selected_variance": float(
            variance[selected].max()
        )
    }

    with open(
        OUT / f"GSE185269_{method}_top209_manifest.json",
        "w"
    ) as f:
        json.dump(manifest, f, indent=2)

    summary.append({
        "method": method,
        "total_features": X.shape[1],
        "selected_features": N_FEATURES,
        "minimum_variance": float(variance[selected].min()),
        "maximum_variance": float(variance[selected].max())
    })

    print("Input features:", X.shape[1])
    print("Selected features:", N_FEATURES)
    print("Saved:", output)

pd.DataFrame(summary).to_csv(
    OUT / "top209_filter_summary.tsv",
    sep="\t",
    index=False
)

print("\n=== FILTERING COMPLETED ===")
