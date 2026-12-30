#!/usr/bin/env python3

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon

YLIM = (0, 1.05)


def _zero_line(ax):
    if YLIM[0] < 0:
        ax.axhline(0, color="grey", lw=0.8, ls="--", zorder=1)


ORDER_BOX = [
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

ORDER_NULL = [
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


BOX_PANELS = [
    ("gao2021", "Gao | Breast | 10x"),
    ("qian2020", "Qian | Breast | 10x"),
    ("olalekan2021", "Olalekan | Ovarian | Drop-seq"),
    ("lee2020", "Lee | Colorectal | 10x"),
]

NULL_TITLES = [
    "Moncada | PDAC_A",
    "Moncada | PDAC_B",
    "Gao | DCIS1",
    "Lee | SMC01",
]


def p_to_star(p):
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


def plot_box_panel(ax, df, dataset_key, title, panel_letter, rng):
    sdf = df[df["dataset_key"] == dataset_key].copy()

    data = [
        sdf[sdf["pathway"] == p]["score"].dropna().values
        for p in ORDER_BOX
    ]

    pos = np.arange(1, len(ORDER_BOX) + 1)

    bp = ax.boxplot(
        data,
        positions=pos,
        widths=0.58,
        patch_artist=True,
        showfliers=False
    )

    for patch, p in zip(bp["boxes"], ORDER_BOX):
        patch.set_facecolor(COLORS[p])
        patch.set_edgecolor(COLORS[p])
        patch.set_alpha(0.40)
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

    # Jittered sample points
    for j, p in enumerate(ORDER_BOX, start=1):
        vals = sdf[sdf["pathway"] == p]["score"].dropna().values

        if len(vals) == 0:
            continue

        x = rng.normal(j, 0.04, size=len(vals))

        ax.scatter(
            x,
            vals,
            s=16,
            color=COLORS[p],
            alpha=0.80,
            edgecolor="none",
            zorder=3
        )

    # Significance stars vs CNA
    for j, p in enumerate(ORDER_BOX, start=1):
        if p == "CNA":
            continue

        pval = paired_p_vs_cna(sdf, p)
        star = p_to_star(pval)

        if star:
            ax.text(
                j,
                1.005,
                star,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=14,
                fontweight="bold",
                color=COLORS[p],
                clip_on=False
            )

    ax.set_title(title, fontsize=21, pad=15)

    ax.set_xticks(pos)
    ax.set_xticklabels([])

    ax.set_xlim(0.5, len(ORDER_BOX) + 0.5)
    ax.set_ylim(*YLIM); _zero_line(ax)

    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax.text(
        -0.070,
        1.025,
        panel_letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=18,
        fontweight="bold",
        clip_on=False
    )


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_null_scores(tsv_path):
    df = pd.read_csv(tsv_path, sep="\t")

    if "score" in df.columns:
        vals = pd.to_numeric(df["score"], errors="coerce").dropna().values
    elif "one_minus_v_measure" in df.columns:
        vals = pd.to_numeric(
            df["one_minus_v_measure"],
            errors="coerce"
        ).dropna().values
    elif "one_minus_ari" in df.columns:
        vals = pd.to_numeric(
            df["one_minus_ari"],
            errors="coerce"
        ).dropna().values
    else:
        raise ValueError(
            f"{tsv_path} must contain column "
            "'one_minus_v_measure' or 'one_minus_ari'"
        )

    if len(vals) == 0:
        raise ValueError(f"No valid null scores found in {tsv_path}")

    return vals


def empirical_p_value(observed_score, null_scores):
    null_scores = np.asarray(null_scores, dtype=float)
    null_scores = null_scores[~np.isnan(null_scores)]

    if len(null_scores) == 0 or pd.isna(observed_score):
        return np.nan

    p = (np.sum(null_scores >= observed_score) + 1) / (len(null_scores) + 1)
    return p


def load_sample_root(sample_root):
    data = {}

    for pathway in ORDER_NULL:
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


def plot_null_panel(ax, sample_data, title, panel_letter):
    present = [
        p for p in ORDER_NULL
        if p in sample_data and len(sample_data[p]["null_scores"]) > 0
    ]

    if len(present) == 0:
        ax.text(
            0.5,
            0.5,
            "No data",
            ha="center",
            va="center",
            transform=ax.transAxes
        )

        ax.set_title(title, fontsize=21, pad=15)
        ax.set_ylim(*YLIM); _zero_line(ax)

        ax.text(
            -0.070,
            1.025,
            panel_letter,
            transform=ax.transAxes,
            fontsize=18,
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
        widths=0.80,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )

    for body, pathway in zip(vp["bodies"], present):
        body.set_facecolor(COLORS[pathway])
        body.set_edgecolor(COLORS[pathway])
        body.set_alpha(0.35)
        body.set_linewidth(1.0)

    # Observed pathway score as black horizontal line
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

    # Significance stars from empirical null p-values
    for x, pathway in zip(positions, present):
        pval = sample_data[pathway].get("empirical_p_value", np.nan)
        star = p_to_star(pval)

        if star:
            ax.text(
                x,
                1.005,
                star,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=14,
                fontweight="bold",
                color=COLORS[pathway],
                clip_on=False
            )

    ax.set_title(title, fontsize=21, pad=15)

    ax.set_xticks(positions)
    ax.set_xticklabels([])

    ax.set_xlim(0.4, len(present) + 0.6)
    ax.set_ylim(*YLIM); _zero_line(ax)

    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax.text(
        -0.070,
        1.025,
        panel_letter,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--scores_tsv", required=True)

    ap.add_argument("--pdac_a_root", required=True)
    ap.add_argument("--pdac_b_root", required=True)
    ap.add_argument("--dcis1_root", required=True)
    ap.add_argument("--smc01_root", required=True)

    ap.add_argument("--out_png", required=True)
    ap.add_argument("--dpi", type=int, default=300)

    args = ap.parse_args()

    df = pd.read_csv(args.scores_tsv, sep="\t")

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(26, 10.5),
        sharey=True
    )

    global YLIM
    _v = list(pd.to_numeric(df["score"], errors="coerce").dropna())
    for _r in [args.pdac_a_root, args.pdac_b_root, args.dcis1_root, args.smc01_root]:
        for _d in load_sample_root(_r).values():
            _v += list(_d["null_scores"]) + [_d["observed_score"]]
    _lo = min(_v) if _v else 0.0
    YLIM = (min(0.0, np.floor((_lo - 0.02) * 10) / 10), 1.05)
    print("[INFO] y-limits:", YLIM)
    rng = np.random.default_rng(0)

    # --------------------------------------------------
    # Top row: A-D study-level perturbation boxplots
    # --------------------------------------------------
    for i, (dataset_key, title) in enumerate(BOX_PANELS):
        plot_box_panel(
            ax=axes[0, i],
            df=df,
            dataset_key=dataset_key,
            title=title,
            panel_letter="ABCD"[i],
            rng=rng
        )

    # --------------------------------------------------
    # Bottom row: E-H sample-level null-model violins
    # --------------------------------------------------
    null_roots = [
        args.pdac_a_root,
        args.pdac_b_root,
        args.dcis1_root,
        args.smc01_root,
    ]

    for i, (root, title) in enumerate(zip(null_roots, NULL_TITLES)):
        sample_data = load_sample_root(root)

        plot_null_panel(
            ax=axes[1, i],
            sample_data=sample_data,
            title=title,
            panel_letter="EFGH"[i]
        )

    # Shared y-label
    fig.supylabel(
        "Perturbation score",
        fontsize=24,
        x=0.012
    )

    # Shared legend
    legend_handles = [
        Patch(
            facecolor=COLORS[p],
            edgecolor=COLORS[p],
            alpha=0.65,
            label=DISPLAY[p]
        )
        for p in ORDER_BOX
    ]


    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=18,
        bbox_to_anchor=(0.5, 0.995)
    )

    fig.subplots_adjust(
        left=0.055,
        right=0.995,
        bottom=0.065,
        top=0.80,
        wspace=0.08,
        hspace=0.27
    )

    outdir = os.path.dirname(args.out_png)

    if outdir:
        os.makedirs(outdir, exist_ok=True)

    plt.savefig(args.out_png, dpi=args.dpi, bbox_inches="tight")
    plt.savefig(os.path.splitext(args.out_png)[0] + ".pdf", bbox_inches="tight")
    print(f"[OK] wrote {os.path.splitext(args.out_png)[0]}.pdf")
    print(f"[OK] wrote {args.out_png}")


if __name__ == "__main__":
    main()