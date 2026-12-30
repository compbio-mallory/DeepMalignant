#!/usr/bin/env python3
"""Publication-quality single-panel prevalence sensitivity figure."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
EXP = ROOT / "gr_revision1/results/sensitivity_gse185269/prevalence_v1"
SUMMARY = EXP / "summary_v2"
FIGDIR = EXP / "figures_v2"
FIGDIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    SUMMARY / "per_run_metrics.tsv",
    sep="\t"
)

levels = [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95, 97]

assert len(df) == 65
assert sorted(df["pct_malignant"].unique()) == levels
assert df.groupby("pct_malignant").size().eq(5).all()

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 400,
})

fig, ax = plt.subplots(figsize=(7.6, 4.6))

metrics = [
    ("precision", "Precision", "#C18B35"),
    ("recall", "Recall", "#33846B"),
    ("f1", "F1 score", "#2463A6"),
]

for metric, label, color in metrics:
    agg = (
        df.groupby("pct_malignant")[metric]
        .agg(["mean", "std"])
        .reindex(levels)
    )

    x = agg.index.to_numpy(dtype=float)
    mean = agg["mean"].to_numpy(dtype=float)
    sd = agg["std"].to_numpy(dtype=float)

    # Five individual replicates per prevalence level.
    ax.scatter(
        df["pct_malignant"],
        df[metric],
        s=18,
        color=color,
        alpha=0.20,
        edgecolors="none",
        zorder=2,
    )

    # Mean +/- SD.
    ax.fill_between(
        x,
        np.clip(mean - sd, 0, 1),
        np.clip(mean + sd, 0, 1),
        color=color,
        alpha=0.12,
        linewidth=0,
        zorder=1,
    )

    ax.plot(
        x,
        mean,
        color=color,
        linewidth=2.2,
        marker="o",
        markersize=5,
        label=label,
        zorder=3,
    )

ax.set_xlim(2, 100)
ax.set_ylim(0, 1.035)

ax.set_xticks(levels)
ax.tick_params(axis="x", labelsize=9)
ax.set_xticklabels(["\n97" if l == 97 else str(l) for l in levels])
ax.set_yticks(np.arange(0, 1.01, 0.2))

ax.set_xlabel("Malignant-cell prevalence (%)")
ax.set_ylabel("Classification performance")

ax.grid(
    axis="y",
    color="#D8DEE5",
    linewidth=0.7,
    alpha=0.8,
)

ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    loc="lower right",
    frameon=False,
)

fig.tight_layout()

for ext in ("svg", "pdf", "png"):
    path = FIGDIR / f"gse185269_prevalence_sensitivity_single_ext.{ext}"
    fig.savefig(
        path,
        bbox_inches="tight",
        facecolor="white",
    )
    print("Saved:", path)

plt.close(fig)
