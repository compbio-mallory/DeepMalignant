#!/usr/bin/env python3

from pathlib import Path
import json
import numpy as np
import pandas as pd
import anndata as ad

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sklearn.metrics import (
    confusion_matrix, precision_score,
    recall_score, f1_score,
    balanced_accuracy_score, accuracy_score
)

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
import sys
SAMPLE = sys.argv[1]
SECTION = sys.argv[2]
EXPECTED_CLEAR = int(sys.argv[3])

BASE = ROOT / "gr_revision1/results/visium_r3q6" / SAMPLE
SOURCE = (
    ROOT / "datasets/visium_r3q6/crc_annotated"
    / "extracted/sample" / SECTION / "spatial"
)
OUT = BASE / "evaluation_v2"
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    ("DeepMalignant", "deepmalignant"),
    ("Constant-edge", "constant"),
    ("CopyKAT", "copykat"),
    ("scMalignantFinder", "scmf"),
    ("Cancer-Finder", "cancerfinder"),
    ("PreCanCell", "precancell"),
]

NORMAL_COLOR = "#1f77b4"
TUMOR_COLOR = "#ff7f0e"
EXCLUDED_COLOR = "#a7a7a7"


def validate_predictions(df, name):
    df = df[["cell_name", "prediction"]].copy()
    df["cell_name"] = df["cell_name"].astype(str)

    if df["cell_name"].duplicated().any():
        raise ValueError(f"Duplicate barcodes: {name}")

    values = df["prediction"].dropna()
    if not values.isin([0, 1, False, True]).all():
        raise ValueError(f"Unexpected prediction values: {name}")

    return df.set_index("cell_name")["prediction"]


def load_gmm(folder):
    prefix = ROOT / "gr_revision1/results/visium_v2" / {"deepmalignant": "v2", "deepmalignant_constant": "v2const"}[folder] / SAMPLE / "seed_42" / "run.autocall2_centerNone_v1"

    cells = pd.read_csv(
        str(prefix) + ".per_cell.tsv", sep="\t"
    )

    # Empty file = the GMM selected no tumor cluster (every spot called normal).
    clusters = set(
        int(x) for x in
        Path(str(prefix) + ".tumor_clusters.txt").read_text().split()
    )

    return validate_predictions(pd.DataFrame({
        "cell_name": cells["cell_name"],
        "prediction": cells["cluster"].isin(clusters).astype(int)
    }), folder)


def load_copykat():
    df = pd.read_csv(
        BASE / "copykat/predictions.tsv",
        sep="\t"
    )

    barcode = (
        df["cell.names"].astype(str)
        .str.replace(r"\.1$", "-1", regex=True)
    )

    labels = df["copykat.pred"].astype(str).str.lower()

    unexpected = set(labels) - {
        "diploid", "aneuploid", "not.defined",
        "c1:diploid:low.conf"
    }
    if unexpected:
        raise ValueError(f"Unexpected CopyKAT labels: {unexpected}")

    return validate_predictions(pd.DataFrame({
        "cell_name": barcode,
        "prediction": labels.map({
            "diploid": 0,
            "aneuploid": 1,
            "not.defined": np.nan,
            "c1:diploid:low.conf": np.nan
        })
    }), "CopyKAT")


def load_scmf():
    path = (
        BASE / "benchmarks/scmalignantfinder/predictions.h5ad"
    )
    a = ad.read_h5ad(path, backed="r")

    try:
        df = pd.DataFrame({
            "cell_name": list(map(str, a.obs_names)),
            "label": a.obs[
                "scMalignantFinder_prediction"
            ].astype(str).to_numpy()
        })
    finally:
        a.file.close()

    labels = df["label"].str.strip().str.lower()
    if not labels.isin(["normal", "malignant"]).all():
        raise ValueError("Unexpected scMalignantFinder labels")

    return validate_predictions(pd.DataFrame({
        "cell_name": df["cell_name"],
        "prediction": labels.eq("malignant").astype(int)
    }), "scMalignantFinder")


def load_cancerfinder():
    df = pd.read_csv(
        BASE / "benchmarks/cancerfinder/predictions.csv"
    )
    scores = pd.to_numeric(df["predict"], errors="raise")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite Cancer-Finder scores")

    return validate_predictions(pd.DataFrame({
        "cell_name": df["sample"],
        "prediction": (scores >= 0.5).astype(int)
    }), "Cancer-Finder")


def load_precancell():
    df = pd.read_csv(
        BASE / "benchmarks/precancell"
        / f"{SAMPLE}_precancell.tsv",
        sep="\t"
    )

    labels = df["pred_label"].astype(str).str.strip().str.lower()

    if not labels.isin(["cancer", "non_cancer"]).all():
        raise ValueError("Unexpected PreCanCell labels")

    return validate_predictions(pd.DataFrame({
        "cell_name": df["Sample"],
        "prediction": labels.eq("cancer").astype(int)
    }), "PreCanCell")


def load_predictions():
    return {
        "deepmalignant": load_gmm("deepmalignant"),
        "constant": load_gmm("deepmalignant_constant"),
        "copykat": load_copykat(),
        "scmf": load_scmf(),
        "cancerfinder": load_cancerfinder(),
        "precancell": load_precancell()
    }


def metrics(y, pred, name, scope, coverage, total):
    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "method": name,
        "scope": scope,
        "evaluated_spots": int(len(y)),
        "eligible_spots": int(total),
        "coverage": float(coverage),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": (
            tn / (tn + fp) if tn + fp else np.nan
        ),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "F1": f1_score(y, pred, zero_division=0)
    }


def load_spatial():
    path = SOURCE / "tissue_positions_list.csv"
    df = pd.read_csv(path, header=None)

    if df.shape[1] != 6:
        raise ValueError("Unexpected spatial coordinate layout")

    df.columns = [
        "cell_name", "in_tissue",
        "array_row", "array_col",
        "pxl_row", "pxl_col"
    ]
    df["cell_name"] = df["cell_name"].astype(str)
    return df


def plot_figure(table):
    spatial = load_spatial()
    positions = spatial.set_index("cell_name")

    if not table.index.isin(positions.index).all():
        missing = table.index.difference(positions.index)
        raise ValueError(f"Spatial coordinates missing: {list(missing[:5])}")

    display = table.join(
        positions[["pxl_row", "pxl_col"]],
        how="left"
    )

    fig, axes = plt.subplots(2, 4, figsize=(20, 10.5))

    image_path = SOURCE / "tissue_hires_image.png"
    image = plt.imread(image_path)

    with open(SOURCE / "scalefactors_json.json") as f:
        scale = json.load(f)["tissue_hires_scalef"]

    ax = axes.flat[0]
    ax.imshow(image)
    ax.set_title("(a) H&E histology", fontsize=12)
    ax.axis("off")

    panels = [
        ("(b) Pathologist annotation", "truth"),
        ("(c) DeepMalignant", "deepmalignant"),
        ("(d) Constant edge", "constant"),
        ("(e) CopyKAT", "copykat"),
        ("(f) scMalignantFinder", "scmf"),
        ("(g) Cancer-Finder", "cancerfinder"),
        ("(h) PreCanCell", "precancell")
    ]

    # All spatial panels use full-resolution coordinates
    # and identical axes.
    x = display["pxl_col"]
    y = display["pxl_row"]

    dx = max(x.max() - x.min(), 1)
    dy = max(y.max() - y.min(), 1)

    xlim = (x.min() - 0.04 * dx, x.max() + 0.04 * dx)
    ylim = (y.max() + 0.04 * dy, y.min() - 0.04 * dy)

    for ax, (title, col) in zip(axes.flat[1:], panels):
        values = display[col]

        normal = values.eq(0)
        tumor = values.eq(1)
        missing = ~(normal | tumor)

        ax.scatter(
            x[missing], y[missing],
            s=15, c=EXCLUDED_COLOR,
            alpha=0.60, linewidths=0,
            rasterized=True
        )
        ax.scatter(
            x[normal], y[normal],
            s=18, c=NORMAL_COLOR,
            alpha=0.80, linewidths=0,
            rasterized=True
        )
        ax.scatter(
            x[tumor], y[tumor],
            s=18, c=TUMOR_COLOR,
            alpha=0.90, linewidths=0,
            rasterized=True
        )

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=12)
        ax.axis("off")

    legend = [
        Line2D([0], [0], linestyle="none", marker="o",
               markerfacecolor=TUMOR_COLOR,
               markeredgecolor="none",
               markersize=8, label="Tumor"),
        Line2D([0], [0], linestyle="none", marker="o",
               markerfacecolor=NORMAL_COLOR,
               markeredgecolor="none",
               markersize=8, label="Normal/stroma"),
        Line2D([0], [0], linestyle="none", marker="o",
               markerfacecolor=EXCLUDED_COLOR,
               markeredgecolor="none",
               markersize=8, label="Excluded/undefined")
    ]

    fig.legend(
        handles=legend, loc="lower center",
        ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 0.005)
    )
    fig.subplots_adjust(
        left=0.02, right=0.98,
        top=0.94, bottom=0.085,
        wspace=0.07, hspace=0.17
    )

    fig.savefig(
        OUT / "crc_pathology_six_methods.png",
        dpi=300, bbox_inches="tight"
    )
    fig.savefig(
        OUT / "crc_pathology_six_methods.pdf",
        bbox_inches="tight"
    )
    plt.close(fig)


def main():
    annotations = pd.read_csv(
        BASE / "pathologist_annotations.tsv",
        sep="\t"
    )

    if annotations["Barcode"].duplicated().any():
        raise ValueError("Duplicate pathology barcodes")

    truth_map = {
        "Tumor": 1,
        "Normal": 0,
        "Excluded": np.nan
    }

    table = annotations.set_index("Barcode")
    table.index.name = "cell_name"
    table["truth"] = table["evaluation_label"].map(truth_map)

    if table["truth"].notna().sum() != EXPECTED_CLEAR:
        raise ValueError(f"Expected {EXPECTED_CLEAR} clear pathology labels")

    preds = load_predictions()

    for _, key in METHODS:
        series = preds[key]

        unknown = series.index.difference(table.index)
        if len(unknown):
            raise ValueError(
                f"{key} has {len(unknown)} unknown barcodes"
            )

        table[key] = series.reindex(table.index)

        print(
            f"{key:20s}: predictions="
            f"{table[key].notna().sum()}/{len(table)}"
        )

    eligible = table["truth"].notna()

    results = []


    # Primary evaluation: each method on available clear labels.
    # A method with no confident calls is reported as unavailable,
    # not silently classified as normal.

    for name, key in METHODS:
        use = eligible & table[key].notna()

        n = int(use.sum())
        coverage = n / int(eligible.sum())

        if n == 0:
            results.append({
                "method": name,
                "scope": "method_available",
                "evaluated_spots": 0,
                "eligible_spots": int(eligible.sum()),
                "coverage": 0.0,
                "TP": np.nan,
                "FP": np.nan,
                "FN": np.nan,
                "TN": np.nan,
                "accuracy": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "specificity": np.nan,
                "balanced_accuracy": np.nan,
                "F1": np.nan
            })
            print(
                f"[UNAVAILABLE] {name}: "
                "no confident predictions on pathology-labelled spots"
            )
            continue

        y = table.loc[use, "truth"].astype(int)
        pred = table.loc[use, key].astype(int)

        if y.nunique() < 2:
            raise ValueError(
                f"Only one pathology class available: {name}"
            )

        results.append(metrics(
            y, pred, name, "method_available",
            coverage, eligible.sum()
        ))

    # Five-method common subset.
    # Exclude CopyKAT because confident prediction coverage is zero.
    comparable = [
        (name, key)
        for name, key in METHODS
        if key != "copykat"
    ]

    common = eligible.copy()

    for _, key in comparable:
        common &= table[key].notna()

    print(
        "\\nFive-method common clear-label spots:",
        int(common.sum()),
        "/",
        int(eligible.sum())
    )

    if not common.any():
        raise ValueError(
            "No shared pathology-labelled spots for five-method comparison"
        )

    y = table.loc[common, "truth"].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "Five-method common subset lacks one pathology class"
        )

    for name, key in comparable:
        pred = table.loc[common, key].astype(int)

        results.append(metrics(
            y, pred,
            name,
            "common_spots",
            common.sum() / eligible.sum(),
            eligible.sum()
        ))

    result = pd.DataFrame(results)

    table.to_csv(
        OUT / "all_predictions_with_pathology.tsv",
        sep="\t"
    )

    result.to_csv(
        OUT / "performance_metrics.tsv",
        sep="\t", index=False
    )

    print("\n========== COMMON-SPOT RESULTS ==========")

    show = result.loc[
        result["scope"] == "common_spots",
        [
            "method", "evaluated_spots", "TP", "FP",
            "FN", "TN", "precision", "recall",
            "specificity", "balanced_accuracy", "F1"
        ]
    ]

    print(show.round(4).to_string(index=False))

    plot_figure(table)

    print("\nSaved outputs:", OUT)


if __name__ == "__main__":
    main()
