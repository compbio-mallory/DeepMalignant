#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GSE185269 orthogonal DNA-based benchmark.

Matches the visual conventions of the manuscript's
existing four-panel benchmark figure.

Single dataset: grouped bars rather than boxplots.
No statistical significance stars.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")

INPUT = (
    ROOT / "gr_revision1/results/gse185269/"
    "benchmarks/comparison_v2/"
    "GSE185269_all_methods_metrics.tsv"
)

OUT = (
    ROOT / "gr_revision1/results/gse185269/"
    "figures"
)

OUT.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------
# Match original manuscript benchmark cosmetics
# -----------------------------------------------

METHOD_ORDER = [
    "DeepMalignant",
    "Ikarus",
    "scMalignantFinder",
    "PreCanCell",
    "CopyKAT",
    "CancerFinder",
]

COLORS = {
    "DeepMalignant": "#D55E00",
    "Ikarus": "#CC79A7",
    "scMalignantFinder": "#E69F00",
    "PreCanCell": "#009E73",
    "CopyKAT": "#56B4E9",
    "CancerFinder": "#7A7A7A",
}

DISPLAY_NAMES = {
    "DeepMalignant": "DeepMalignant",
    "Ikarus": "Ikarus",
    "scMalignantFinder": "scMalignantFinder",
    "PreCanCell": "PreCanCell",
    "CopyKAT": "CopyKAT",
    "CancerFinder": "Cancer-Finder",
}

METRICS = ["recall", "precision", "f1"]

METRIC_LABELS = [
    "Recall",
    "Precision",
    "F1 score",
]

# Original figure styling
BOX_ALPHA = 0.50
BOX_LW = 1.2

# -----------------------------------------------
# Load and verify
# -----------------------------------------------

df = pd.read_csv(INPUT, sep="\t")

required = {"method", "precision", "recall", "f1"}
assert required.issubset(df.columns), (
    f"Missing columns: {required - set(df.columns)}"
)

assert df["method"].is_unique
assert set(METHOD_ORDER).issubset(set(df["method"]))

df = df.set_index("method").loc[METHOD_ORDER]

for metric in METRICS:
    values = df[metric].astype(float)
    assert values.notna().all()
    assert values.between(0, 1).all()

if "n_evaluable" in df.columns:
    assert (df["n_evaluable"] == 843).all()

print("=== ORTHOGONAL DNA BENCHMARK ===")
print(
    df[["precision", "recall", "f1"]]
    .round(4)
    .to_string()
)

# -----------------------------------------------
# Figure
# -----------------------------------------------

plt.style.use("seaborn-v0_8")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
})

fig, ax = plt.subplots(
    figsize=(12.8, 5.5)
)

# Same inter-metric spacing as original template.
base = np.arange(len(METRICS)) * 1.95

# Five method positions per metric group.
offsets = np.linspace(-0.52, 0.52, len(METHOD_ORDER))

bar_width = 0.20

for mi, method in enumerate(METHOD_ORDER):

    color = COLORS[method]
    vals = df.loc[method, METRICS].to_numpy(dtype=float)

    positions = base + offsets[mi]

    bars = ax.bar(
        positions,
        vals,
        width=bar_width,
        color=color,
        edgecolor=color,
        linewidth=BOX_LW,
        alpha=0.75,
        zorder=3,
    )

    for x, value in zip(positions, vals):

        # Explicitly display zero-valued results.
        if value == 0:
            ax.text(
                x,
                0.018,
                "0",
                ha="center",
                va="bottom",
                fontsize=9,
                color=color,
                fontweight="bold",
                zorder=5,
            )
            continue

        ax.text(
            x,
            value + 0.018,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="black",
            zorder=5,
        )

# -----------------------------------------------
# Axes: consistent with original template
# -----------------------------------------------

ax.set_xticks(base)
ax.set_xticklabels(
    METRIC_LABELS,
    fontsize=15,
)

ax.set_ylabel(
    "Score",
    fontsize=17,
)

ax.set_ylim(0, 1.12)
ax.set_xlim(base[0] - 0.85, base[-1] + 0.85)

ax.set_yticks(
    [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
)

ax.tick_params(
    axis="y",
    labelsize=12,
)

ax.grid(False)
ax.yaxis.grid(
    True,
    alpha=0.22,
    linestyle=":",
    linewidth=0.8,
    zorder=0,
)
ax.xaxis.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_linewidth(1.0)
ax.spines["bottom"].set_linewidth(1.0)

# -----------------------------------------------
# Title
# -----------------------------------------------


# -----------------------------------------------
# Legend: same order, colors and positioning
# -----------------------------------------------

legend_handles = [
    Line2D(
        [0], [0],
        color=COLORS[m],
        lw=8,
        label=DISPLAY_NAMES[m],
    )
    for m in METHOD_ORDER
]

fig.legend(
    handles=legend_handles,
    loc="upper center",
    ncol=len(METHOD_ORDER),
    frameon=False,
    bbox_to_anchor=(0.5, 1),
    handlelength=1.2,
    columnspacing=0.95,
    borderaxespad=0.02,
    fontsize=13,
)

fig.subplots_adjust(
    top=0.91,
    bottom=0.15,
    left=0.085,
    right=0.99,
)

# -----------------------------------------------
# Save publication-quality figures
# -----------------------------------------------

stem = OUT / "GSE185269_orthogonal_DNA_benchmark_six_methods_v2"

for extension in ["png", "pdf", "svg"]:
    path = stem.with_suffix("." + extension)

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white",
    )

    print("[SAVED]", path)

plt.close(fig)

print("\nFIGURE GENERATION COMPLETE")
