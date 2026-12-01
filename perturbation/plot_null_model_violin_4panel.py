#!/usr/bin/env python3
import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ORDER = [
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

COLOR_MAP = {
    "normal_enriched": "#1b9e77",
    "Invasion": "#56B4E9",
    "DNA_damage": "#CC79A7",
    "DNA_repair": "#E69F00",
    "Cell_Cycle": "#0072B2",
    "enabling_replicative_immortality": "#F0E442",
    "resisting_cell_death": "#8c564b",
    "evading_growth_supressors": "#999999",
    "genome_instability_and_mutation": "#999933",
}

def read_json(path):
    with open(path, "r") as f:
        return json.load(f)

def load_null_scores(tsv_path):
    df = pd.read_csv(tsv_path, sep="\t")

    if "one_minus_v_measure" in df.columns:
        vals = pd.to_numeric(df["one_minus_v_measure"], errors="coerce").dropna().values
    elif "one_minus_ari" in df.columns:
        vals = pd.to_numeric(df["one_minus_ari"], errors="coerce").dropna().values
    else:
        raise ValueError(
            f"{tsv_path} must contain column 'one_minus_v_measure' or 'one_minus_ari'"
        )

    if len(vals) == 0:
        raise ValueError(f"No valid perturbation score values found in {tsv_path}")

    return vals

def empirical_p_value(observed_score, null_scores):
    """
    One-sided empirical p-value.
    Tests whether observed perturbation score is unusually high
    compared with the null distribution.

    Uses +1 correction:
        p = (number of null >= observed + 1) / (number of null + 1)
    """
    null_scores = np.asarray(null_scores, dtype=float)
    null_scores = null_scores[~np.isnan(null_scores)]

    if len(null_scores) == 0 or pd.isna(observed_score):
        return np.nan

    p = (np.sum(null_scores >= observed_score) + 1) / (len(null_scores) + 1)
    return p

def p_to_star(p):
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""

def load_sample_root(sample_root):
    data = {}

    for pathway in ORDER:
        pdir = os.path.join(sample_root, pathway)
        summary_json = os.path.join(pdir, "summary.json")
        null_tsv = os.path.join(pdir, "null_scores.tsv")

        if not (os.path.exists(summary_json) and os.path.exists(null_tsv)):
            continue

        summ = read_json(summary_json)
        null_scores = load_null_scores(null_tsv)

        if "observed_score" not in summ:
            raise ValueError(f"{summary_json} must contain 'observed_score'")

        observed_score = float(summ["observed_score"])
        pval = empirical_p_value(observed_score, null_scores)

        data[pathway] = {
            "observed_score": observed_score,
            "null_scores": null_scores,
            "empirical_p_value": pval,
        }

    return data

def plot_panel(ax, sample_data, title, panel_letter):
    present = [
        p for p in ORDER
        if p in sample_data and len(sample_data[p]["null_scores"]) > 0
    ]

    if len(present) == 0:
        ax.text(
            0.5, 0.5,
            "No data",
            ha="center",
            va="center",
            transform=ax.transAxes
        )
        ax.set_title(title, fontsize=16, pad=16)

        ax.text(
            -0.065, 1.025,
            panel_letter,
            transform=ax.transAxes,
            fontsize=22,
            fontweight="bold",
            ha="left",
            va="bottom",
            clip_on=False
        )
        return

    positions = np.arange(1, len(present) + 1)
    violin_data = [sample_data[p]["null_scores"] for p in present]

    vp = ax.violinplot(
        violin_data,
        positions=positions,
        widths=0.8,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )

    for body, pathway in zip(vp["bodies"], present):
        body.set_facecolor(COLOR_MAP[pathway])
        body.set_edgecolor(COLOR_MAP[pathway])
        body.set_alpha(0.35)
        body.set_linewidth(1.0)

    # observed score as black horizontal line
    for x, pathway in zip(positions, present):
        obs = sample_data[pathway]["observed_score"]
        ax.hlines(
            obs,
            x - 0.32,
            x + 0.32,
            color="black",
            linewidth=2.0,
            zorder=5
        )

    all_vals = []
    for pathway in present:
        all_vals.extend(sample_data[pathway]["null_scores"].tolist())
        all_vals.append(sample_data[pathway]["observed_score"])

    ax.set_xlim(0.4, len(present) + 0.6)
    ax.set_ylim(0, 1.05)

    ax.set_title(title, fontsize=16, pad=17)
    ax.set_ylabel("Perturbation score", fontsize=14)

    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # remove x-axis labels; legend is enough
    ax.set_xticks(positions)
    ax.set_xticklabels([])

    # significance stars outside top border
    for x, pathway in zip(positions, present):
        pval = sample_data[pathway].get("empirical_p_value", np.nan)
        star = p_to_star(pval)

        if star:
            ax.text(
                x,
                1.018,
                star,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=16,
                fontweight="bold",
                color=COLOR_MAP[pathway],
                clip_on=False
            )

    # panel letter outside top-left of plotting box
    ax.text(
        -0.065,
        1.025,
        panel_letter,
        transform=ax.transAxes,
        fontsize=22,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdac_a_root", required=True)
    ap.add_argument("--pdac_b_root", required=True)
    ap.add_argument("--dcis1_root", required=True)
    ap.add_argument("--smc01_root", required=True)
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    roots = [
        args.pdac_a_root,
        args.pdac_b_root,
        args.dcis1_root,
        args.smc01_root,
    ]

    titles = ["Moncada | PDAC_A", "Moncada | PDAC_B", "Gao | DCIS1", "Lee | SMC01"]
    letters = ["E", "F", "G", "H"]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(18, 12),
        sharey=True
    )

    axes = axes.ravel()

    for i, (root, title, letter) in enumerate(zip(roots, titles, letters)):
        sample_data = load_sample_root(root)
        plot_panel(axes[i], sample_data, title, letter)

    legend_handles = [
        Patch(
            facecolor=COLOR_MAP[p],
            edgecolor=COLOR_MAP[p],
            alpha=0.6,
            label=DISPLAY[p]
        )
        for p in ORDER
    ]

    legend_handles.append(
        Line2D(
            [0],
            [0],
            color="black",
            lw=2,
            label="Observed pathway score"
        )
    )

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 1.01),
    )

    fig.suptitle(
        "Null-model perturbation analysis",
        fontsize=20,
        y=1.045
    )

    fig.subplots_adjust(
        left=0.075,
        right=0.99,
        bottom=0.06,
        top=0.84,
        wspace=0.08,
        hspace=0.22
    )

    outdir = os.path.dirname(args.out_png)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    plt.savefig(args.out_png, dpi=args.dpi, bbox_inches="tight")
    print(f"[OK] wrote {args.out_png}")

if __name__ == "__main__":
    main()