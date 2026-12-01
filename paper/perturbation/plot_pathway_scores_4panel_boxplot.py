#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import wilcoxon

ORDER = [
    "CNA",
    "normal_enriched",
    "Invasion",
    "DNA_damage",
    "DNA_repair",
    "Cell_Cycle",
    "enabling_replicative_immortality",
    "resisting_cell_death",
    "evading_growth_supressors",
    "genome_instability_and_mutation",
]

DISPLAY = {
    "CNA": "CNA",
    "normal_enriched": "Normal-enriched",
    "Invasion": "Invasion",
    "DNA_damage": "DNA damage",
    "DNA_repair": "DNA repair",
    "Cell_Cycle": "Cell cycle",
    "enabling_replicative_immortality": "Replicative immortality",
    "resisting_cell_death": "Resisting cell death",
    "evading_growth_supressors": "Evading growth suppressors",
    "genome_instability_and_mutation": "Genome instability & mutation",
}

COLORS = {
    "CNA": "#D95F02",
    "normal_enriched": "#1B9E77",
    "Invasion": "#56B4E9",
    "DNA_damage": "#CC79A7",
    "DNA_repair": "#E69F00",
    "Cell_Cycle": "#0072B2",
    "enabling_replicative_immortality": "#F0E442",
    "resisting_cell_death": "#8C564B",
    "evading_growth_supressors": "#999999",
    "genome_instability_and_mutation": "#A6A631",
}

PANELS = [
    ("gao2021", "Gao | Breast | 10x"),
    ("qian2020", "Qian | Breast | 10x"),
    ("olalekan2021", "Olalekan | Ovarian | Drop-seq"),
    ("lee2020", "Lee | Colorectal | 10x"),
]

def p_to_star(p):
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""

def paired_p_vs_cna(sdf, pathway):
    wide = sdf[sdf["pathway"].isin(["CNA", pathway])].pivot(
        index="sample",
        columns="pathway",
        values="score"
    )
    wide = wide.dropna()

    if wide.shape[0] < 2:
        return np.nan

    try:
        _, p = wilcoxon(
            wide["CNA"],
            wide[pathway],
            alternative="two-sided"
        )
        return p
    except Exception:
        return np.nan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores_tsv", required=True)
    ap.add_argument("--out_png", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.scores_tsv, sep="\t")

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10),
        sharey=True
    )
    axes = axes.flatten()

    rng = np.random.default_rng(0)

    for i, (dataset_key, title) in enumerate(PANELS):
        ax = axes[i]
        sdf = df[df["dataset_key"] == dataset_key].copy()

        data = [
            sdf[sdf["pathway"] == p]["score"].dropna().values
            for p in ORDER
        ]
        pos = np.arange(1, len(ORDER) + 1)

        bp = ax.boxplot(
            data,
            positions=pos,
            widths=0.58,
            patch_artist=True,
            showfliers=False
        )

        for patch, p in zip(bp["boxes"], ORDER):
            patch.set_facecolor(COLORS[p])
            patch.set_edgecolor(COLORS[p])
            patch.set_alpha(0.4)
            patch.set_linewidth(1.2)

        for whisker in bp["whiskers"]:
            whisker.set_color("black")
            whisker.set_linewidth(1.0)

        for cap in bp["caps"]:
            cap.set_color("black")
            cap.set_linewidth(1.0)

        for med in bp["medians"]:
            med.set_color("black")
            med.set_linewidth(1.35)

        # jittered sample points
        for j, p in enumerate(ORDER, start=1):
            vals = sdf[sdf["pathway"] == p]["score"].dropna().values
            if len(vals) == 0:
                continue

            x = rng.normal(j, 0.04, size=len(vals))

            ax.scatter(
                x,
                vals,
                s=18,
                color=COLORS[p],
                alpha=0.8,
                edgecolor="none",
                zorder=3
            )

        # Panel title: slightly above axis, but not too high
        ax.set_title(title, fontsize=16, pad=17)

        ax.set_ylabel("Perturbation score", fontsize=14)
        ax.set_xticks(pos)
        ax.set_xticklabels([""] * len(pos))

        ax.set_xlim(0.5, len(ORDER) + 0.5)
        ax.set_ylim(0, 1.05)

        ax.grid(axis="y", linestyle="--", alpha=0.35)

        # Significance stars vs CNA
        # Outside plotting box, but tuned to avoid title overlap
        for j, p in enumerate(ORDER, start=1):
            if p == "CNA":
                continue

            pval = paired_p_vs_cna(sdf, p)
            star = p_to_star(pval)

            if star:
                ax.text(
                    j,
                    1.001,
                    star,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=15,
                    fontweight="bold",
                    color=COLORS[p],
                    clip_on=False
                )

        # Panel letters outside the plotting box, top-left
        ax.text(
            -0.055,
            1.025,
            "ABCD"[i],
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=18,
            fontweight="bold",
            clip_on=False
        )

    handles = [
        Patch(
            facecolor=COLORS[p],
            edgecolor=COLORS[p],
            alpha=0.7,
            label=DISPLAY[p]
        )
        for p in ORDER
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        frameon=False,
        title="Pathways / CNA",
        bbox_to_anchor=(0.5, 0.995)
    )

    # Tune spacing:
    # top leaves room for legend
    # hspace gives room between top-panel stars/titles and lower panels
    fig.subplots_adjust(
        left=0.075,
        right=0.99,
        bottom=0.06,
        top=0.80,
        wspace=0.07,
        hspace=0.20
    )

    plt.savefig(args.out_png, dpi=300, bbox_inches="tight")
    print(f"[OK] wrote {args.out_png}")

if __name__ == "__main__":
    main()