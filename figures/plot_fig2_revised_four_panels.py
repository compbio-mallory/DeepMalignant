#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    from scipy.stats import ttest_rel
except Exception as e:
    raise SystemExit(
        "[error] SciPy is required.\n"
        "Install with: conda install scipy\n"
        f"Details: {e}"
    )


# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------

METHOD_ORDER_DEFAULT = [
    "ours",
    "ikarus",
    "scmalignantfinder",
    "precancell",
    "copykat",
    "cancerfinder",
    "infercnv",
]

COLORS = {
    "ours": "#D55E00",
    "ikarus": "#CC79A7",
    "scmalignantfinder": "#E69F00",
    "precancell": "#009E73",
    "copykat": "#56B4E9",
    "cancerfinder": "#7A7A7A",
    "infercnv": "#8C564B",
}

DISPLAY_NAMES = {
    "ours": "DeepMalignant",
    "ikarus": "Ikarus",
    "scmalignantfinder": "scMalignantFinder",
    "precancell": "PreCanCell",
    "copykat": "CopyKAT",
    "cancerfinder": "Cancer-Finder",
    "infercnv": "inferCNV",
}

METRIC_ORDER = ["recall", "precision", "F1"]

METRIC_LABELS = {
    "recall": "Recall",
    "precision": "Precision",
    "F1": "F1 score",
}

BASELINE_METHOD = "ours"

BOX_WIDTH = 0.17
BOX_LW = 1.0
WHISKER_LW = 1.2
MEDIAN_LW = 1.7
CAP_LW = 1.1
BOX_ALPHA = 0.50

POINT_SIZE = 13
POINT_ALPHA = 0.65

PANEL_LETTERS = ["A", "B", "C", "D"]

# Full 0–1 score range plus enough room for significance stars.
YMIN = 0.0
YMAX = 1.16

# Stars: placed just above the data area (YMAX=1.0 equivalent in data coords),
# matching the second script's approach: star_y = y_max_plot + STAR_TOP_PAD_FRAC * data_range
# Here the "data area" top is 1.0, so we place stars just above 1.0.
STAR_TOP_PAD_FRAC = 0.04   # fraction of the 0–1 data range above 1.0


# ---------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------

def canonical_method(x: str) -> str:
    """Normalize method naming variants across CSV files."""
    x = str(x).strip().lower()

    aliases = {
        "ours": "ours",
        "deepmalignant": "ours",
        "deep_malignant": "ours",
        "deepmalig": "ours",

        "ikarus": "ikarus",

        "scmalignantfinder": "scmalignantfinder",
        "scmalignantfinder ": "scmalignantfinder",

        "precancell": "precancell",
        "pre-can-cell": "precancell",
        "precan cell": "precancell",

        "copykat": "copykat",

        "cancerfinder": "cancerfinder",
        "cancer-finder": "cancerfinder",
        "cancer_finder": "cancerfinder",

        "infercnv": "infercnv",
    }

    return aliases.get(x, x)


def canonical_metric(x: str) -> str:
    x = str(x).strip().lower()

    if x == "recall":
        return "recall"
    if x == "precision":
        return "precision"
    if x in {"f1", "f1 score"}:
        return "F1"

    return x


def read_summary(csv_path: Path, study_name: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required = {"dataset", "sample", "n_cells", "method", "metric", "value"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{csv_path}: missing required columns: {sorted(missing)}"
        )

    df = df.copy()

    df["sample"] = df["sample"].astype(str).str.strip()
    df["method"] = df["method"].map(canonical_method)
    df["metric"] = df["metric"].map(canonical_metric)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    # Important: use study + sample for paired tests.
    # This avoids accidental matching when different datasets have
    # similar sample IDs.
    df["study"] = study_name
    df["sample_key"] = df["study"] + "::" + df["sample"]

    df = df.dropna(subset=["value"])
    df = df[df["metric"].isin(METRIC_ORDER)].copy()

    if df.empty:
        raise ValueError(f"{csv_path}: no usable rows after filtering.")

    return df


def infer_method_order(methods_present: List[str]) -> List[str]:
    ordered = []
    seen = set()

    for method in METHOD_ORDER_DEFAULT:
        if method in methods_present and method not in seen:
            ordered.append(method)
            seen.add(method)

    extras = sorted([m for m in methods_present if m not in seen])
    ordered.extend(extras)

    return ordered


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

def p_to_star(p: float) -> str:
    """
    Only use the two significance levels requested:
      *  p < 0.05
      ** p < 0.01
    """
    if not np.isfinite(p):
        return ""

    if p < 0.01:
        return "**"

    if p < 0.05:
        return "*"

    return ""


def compute_significance_results(
    df: pd.DataFrame,
    methods: List[str],
    baseline_method: str = BASELINE_METHOD,
) -> Dict[Tuple[str, str], Dict[str, object]]:

    results: Dict[Tuple[str, str], Dict[str, object]] = {}

    if baseline_method not in set(df["method"]):
        return results

    for metric in METRIC_ORDER:
        base_df = (
            df.loc[
                (df["metric"] == metric)
                & (df["method"] == baseline_method),
                ["sample_key", "value"],
            ]
            .dropna()
            .drop_duplicates("sample_key")
            .rename(columns={"value": "base_value"})
        )

        for method in methods:
            if method == baseline_method:
                continue

            method_df = (
                df.loc[
                    (df["metric"] == metric)
                    & (df["method"] == method),
                    ["sample_key", "value"],
                ]
                .dropna()
                .drop_duplicates("sample_key")
                .rename(columns={"value": "method_value"})
            )

            merged = pd.merge(
                base_df,
                method_df,
                on="sample_key",
                how="inner",
            ).dropna()

            n_pairs = len(merged)

            if n_pairs < 2:
                results[(metric, method)] = {
                    "n_pairs": n_pairs,
                    "p_value": np.nan,
                    "star": "",
                }
                continue

            try:
                _, p_value = ttest_rel(
                    merged["base_value"].to_numpy(dtype=float),
                    merged["method_value"].to_numpy(dtype=float),
                )
            except Exception:
                p_value = np.nan

            results[(metric, method)] = {
                "n_pairs": n_pairs,
                "p_value": float(p_value) if np.isfinite(p_value) else np.nan,
                "star": p_to_star(p_value),
            }

    return results


def print_significance_table(
    panel_name: str,
    results: Dict[Tuple[str, str], Dict[str, object]],
    methods: List[str],
):
    print(f"\n[{panel_name}] paired t-tests: DeepMalignant vs other methods")

    for metric in METRIC_ORDER:
        print(f"\nMetric: {METRIC_LABELS[metric]}")

        for method in methods:
            if method == BASELINE_METHOD:
                continue

            info = results.get((metric, method), {})
            n_pairs = info.get("n_pairs", 0)
            p_value = info.get("p_value", np.nan)
            star = info.get("star", "")

            p_text = f"{p_value:.6g}" if np.isfinite(p_value) else "NA"

            print(
                f"  ours vs {DISPLAY_NAMES.get(method, method):<20} "
                f"n={n_pairs:<3d} p={p_text:<10} star='{star}'"
            )


# ---------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------

def style_boxplot(bp, color: str):
    for box in bp["boxes"]:
        box.set(
            facecolor=color,
            edgecolor=color,
            linewidth=BOX_LW,
            alpha=BOX_ALPHA,
        )

    for whisker in bp["whiskers"]:
        whisker.set(color=color, linewidth=WHISKER_LW)

    for cap in bp["caps"]:
        cap.set(color=color, linewidth=CAP_LW)

    for median in bp["medians"]:
        median.set(color="black", linewidth=MEDIAN_LW)


def draw_distribution(
    ax,
    values: np.ndarray,
    x: float,
    color: str,
    style: str,
    rng: np.random.Generator,
):
    """Draw a boxplot or violin plus jittered per-sample points."""

    if style == "box":
        bp = ax.boxplot(
            [values],
            positions=[x],
            widths=BOX_WIDTH,
            patch_artist=True,
            whis=(0, 100),
            showfliers=False,
        )
        style_boxplot(bp, color)

    elif style == "violin":
        vp = ax.violinplot(
            [values],
            positions=[x],
            widths=0.28,
            showmeans=False,
            showmedians=True,
            showextrema=True,
        )

        for body in vp["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(BOX_ALPHA)
            body.set_linewidth(0.9)

        for key in ["cmins", "cmaxes", "cbars"]:
            if key in vp:
                vp[key].set_color(color)
                vp[key].set_linewidth(1.0)

        if "cmedians" in vp:
            vp["cmedians"].set_color("black")
            vp["cmedians"].set_linewidth(MEDIAN_LW)

    else:
        raise ValueError(f"Unsupported style: {style}")

    # jitter = rng.uniform(-0.045, 0.045, size=len(values))

    # ax.scatter(
    #     np.repeat(x, len(values)) + jitter,
    #     values,
    #     s=POINT_SIZE,
    #     color=color,
    #     alpha=POINT_ALPHA,
    #     edgecolors="none",
    #     zorder=5,
    # )


def draw_panel(
    ax,
    df: pd.DataFrame,
    methods: List[str],
    sig_results: Dict[Tuple[str, str], Dict[str, object]],
    panel_letter: str,
    panel_title: str,
    show_ylabel: bool,
    style: str,
    show_stars: bool,
):
    metric_centers = np.array([0.0, 2.4, 4.8])

    if len(methods) == 1:
        offsets = np.array([0.0])
    else:
        offsets = np.linspace(-0.74, 0.74, len(methods))

    method_to_offset = {
        method: offsets[i]
        for i, method in enumerate(methods)
    }

    rng = np.random.default_rng(20260626)

    for method_index, method in enumerate(methods):
        color = COLORS.get(method, "#666666")

        for metric_index, metric in enumerate(METRIC_ORDER):
            values = (
                df.loc[
                    (df["method"] == method)
                    & (df["metric"] == metric),
                    "value",
                ]
                .dropna()
                .to_numpy(dtype=float)
            )

            if values.size == 0:
                continue

            x = metric_centers[metric_index] + method_to_offset[method]

            draw_distribution(
                ax=ax,
                values=values,
                x=x,
                color=color,
                style=style,
                rng=rng,
            )

    # ----------------------------------------------------------------
    # Significance stars — placed at a single fixed y just above the
    # data area top (1.0), matching the second script's approach:
    #   star_y = y_data_top + STAR_TOP_PAD_FRAC * data_range
    # All stars sit on the same horizontal line, one per method per
    # metric, coloured by the competing method.
    # ----------------------------------------------------------------
    if show_stars:
        # Place stars just above the gray panel area (YMAX), not above 1.0.
        # YMAX is already the top of the axes, so a small positive offset
        # in data coords lands cleanly above the gray box without
        # overlapping the panel title.
        star_y = YMAX + 0.01   # just above the gray area top

        for method in methods:
            if method == BASELINE_METHOD:
                continue

            color = COLORS.get(method, "#666666")

            for metric_index, metric in enumerate(METRIC_ORDER):
                info = sig_results.get((metric, method), {})
                star = str(info.get("star", ""))

                if star:
                    x = metric_centers[metric_index] + method_to_offset[method]
                    ax.text(
                        x,
                        star_y,
                        star,
                        ha="center",
                        va="bottom",
                        fontsize=11,
                        fontweight="bold",
                        color=color,
                        zorder=10,
                        clip_on=False,
                    )

    ax.set_xlim(metric_centers[0] - 1.05, metric_centers[-1] + 1.05)
    ax.set_ylim(YMIN, YMAX)

    ax.set_xticks(metric_centers)
    ax.set_xticklabels(
        [METRIC_LABELS[m] for m in METRIC_ORDER],
        fontsize=12,
    )

    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.tick_params(axis="y", labelsize=10)

    if show_ylabel:
        ax.set_ylabel("Score", fontsize=13)

    ax.set_title(panel_title, fontsize=13, pad=18)

    ax.grid(False)
    ax.yaxis.grid(
        True,
        alpha=0.25,
        linestyle=":",
        linewidth=0.8,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.text(
        -0.08,
        1.09,
        panel_letter,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=18,
        fontweight="bold",
    )


# ---------------------------------------------------------------------
# Main figure
# ---------------------------------------------------------------------

def make_figure(
    moncada_path: Path,
    gao_path: Path,
    qian_path: Path,
    lee_path: Path,
    olalekan_path: Path,
    out_path: Path,
    style: str,
    show_stars: bool,
    print_stats: bool,
):
    moncada = read_summary(moncada_path, "Moncada")
    gao = read_summary(gao_path, "Gao")
    qian = read_summary(qian_path, "Qian")
    lee = read_summary(lee_path, "Lee")
    olalekan = read_summary(olalekan_path, "Olalekan")

    # Panel A: all five study groups.
    panel_a = pd.concat(
        [moncada, gao, qian, lee, olalekan],
        ignore_index=True,
    )

    # Panel B: breast cancer 10x studies together.
    panel_b = pd.concat([gao, qian], ignore_index=True)

    # Panel C: colorectal.
    panel_c = lee.copy()

    # Panel D: ovarian.
    panel_d = olalekan.copy()

    all_methods = infer_method_order(
        panel_a["method"].dropna().unique().tolist()
    )

    panel_configs = [
        {
            "letter": "A",
            "title": "Five benchmark datasets combined",
            "df": panel_a,
        },
        {
            "letter": "B",
            "title": "(Gao + Qian) | Breast | 10x",
            "df": panel_b,
        },
        {
            "letter": "C",
            "title": "Lee | Colorectal | 10x",
            "df": panel_c,
        },
        {
            "letter": "D",
            "title": "Olalekan | Ovarian | Drop Seq",
            "df": panel_d,
        },
    ]

    for panel in panel_configs:
        panel_methods = infer_method_order(
            panel["df"]["method"].dropna().unique().tolist()
        )
        panel["methods"] = panel_methods

        if show_stars:
            panel["sig_results"] = compute_significance_results(
                panel["df"],
                panel_methods,
            )
        else:
            panel["sig_results"] = {}

        if print_stats and show_stars:
            print_significance_table(
                panel["letter"] + ": " + panel["title"],
                panel["sig_results"],
                panel_methods,
            )

    # Regular, balanced 2x2 layout.
    plt.style.use("seaborn-v0_8")
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15.5, 10.0),
        sharey=True,
    )

    axes = axes.ravel()

    for i, panel in enumerate(panel_configs):
        draw_panel(
            ax=axes[i],
            df=panel["df"],
            methods=panel["methods"],
            sig_results=panel["sig_results"],
            panel_letter=panel["letter"],
            panel_title=panel["title"],
            show_ylabel=(i % 2 == 0),
            style=style,
            show_stars=show_stars,
        )

    # Restore y tick labels on right-side panels despite sharey=True.
    for i in [1, 3]:
        axes[i].tick_params(axis="y", labelleft=True)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=COLORS.get(method, "#666666"),
            lw=7,
            label=DISPLAY_NAMES.get(method, method),
        )
        for method in all_methods
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=len(legend_handles),
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
        handlelength=1.1,
        columnspacing=0.95,
        fontsize=11,
    )

    fig.subplots_adjust(
        top=0.89,
        bottom=0.08,
        left=0.07,
        right=0.985,
        hspace=0.42,
        wspace=0.20,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        out_path,
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.08,
    )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create revised Figure 2 with a regular 2x2 layout. "
            "A=all five studies, B=Gao+Qian, C=Lee, D=Olalekan."
        )
    )

    parser.add_argument("--moncada", required=True)
    parser.add_argument("--gao", required=True)
    parser.add_argument("--qian", required=True)
    parser.add_argument("--lee", required=True)
    parser.add_argument("--olalekan", required=True)

    parser.add_argument(
        "--out",
        required=True,
        help="Output figure path (.png or .pdf)",
    )

    parser.add_argument(
        "--style",
        choices=["box", "violin"],
        default="box",
        help="Distribution style. Default: box",
    )

    parser.add_argument(
        "--no-stars",
        action="store_true",
        help="Disable paired t-test significance stars.",
    )

    parser.add_argument(
        "--quiet-stats",
        action="store_true",
        help="Do not print paired t-test results in the terminal.",
    )

    args = parser.parse_args()

    make_figure(
        moncada_path=Path(args.moncada),
        gao_path=Path(args.gao),
        qian_path=Path(args.qian),
        lee_path=Path(args.lee),
        olalekan_path=Path(args.olalekan),
        out_path=Path(args.out),
        style=args.style,
        show_stars=not args.no_stars,
        print_stats=not args.quiet_stats,
    )

    print(f"\n[OK] wrote {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
