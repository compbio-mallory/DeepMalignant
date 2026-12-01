#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    "cancerfinder": "cancer-finder",
    "infercnv": "inferCNV",
}

AXIS_ORDER = [
    ("PDAC_A", "recall", "PDAC_A\nRecall"),
    ("PDAC_A", "precision", "PDAC_A\nPrecision"),
    ("PDAC_B", "recall", "PDAC_B\nRecall"),
    ("PDAC_B", "precision", "PDAC_B\nPrecision"),
]


def read_summary(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    req = {"dataset", "sample", "method", "metric", "value"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df["dataset"] = df["dataset"].astype(str).str.strip()
    df["sample"] = df["sample"].astype(str).str.strip()
    df["method"] = df["method"].astype(str).str.strip().str.lower()
    df["metric"] = df["metric"].astype(str).str.strip()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    metric_map = {
        "recall": "recall",
        "precision": "precision",
        "f1": "F1",
        "F1": "F1",
        "f1 score": "F1",
    }
    df["metric"] = df["metric"].map(lambda x: metric_map.get(x, x))

    df = df.dropna(subset=["value"])
    df = df[df["metric"].isin(["recall", "precision"])].copy()

    if df.empty:
        raise ValueError("No plottable recall/precision rows found in input CSV.")

    return df


def infer_method_order(methods_present: list[str]) -> list[str]:
    ordered = []
    seen = set()
    for m in METHOD_ORDER_DEFAULT:
        if m in methods_present and m not in seen:
            ordered.append(m)
            seen.add(m)
    extras = [m for m in methods_present if m not in seen]
    ordered.extend(sorted(extras))
    return ordered


def method_display_name(m: str) -> str:
    return DISPLAY_NAMES.get(m, m)


def default_outpath(input_csv: Path, out_format: str) -> Path:
    return input_csv.parent / f"{input_csv.stem}_radar.{out_format}"


def prepare_radar_df(df: pd.DataFrame) -> pd.DataFrame:
    wide = (
        df.pivot_table(
            index=["method"],
            columns=["sample", "metric"],
            values="value",
            aggfunc="first",
        )
        .sort_index(axis=1)
    )

    needed = [(sample, metric) for sample, metric, _ in AXIS_ORDER]
    missing = [col for col in needed if col not in wide.columns]
    if missing:
        raise ValueError(f"Missing required sample/metric combinations: {missing}")

    return wide


def make_figure(
    wide_df: pd.DataFrame,
    out_path: Path,
    rmin: float,
    rmax: float,
    fill_alpha: float,
):
    methods = infer_method_order(wide_df.index.tolist())
    methods = [m for m in methods if m in wide_df.index]

    labels = [lab for _, _, lab in AXIS_ORDER]
    n_axes = len(labels)

    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
    angles += angles[:1]

    plt.style.use("seaborn-v0_8")
    fig = plt.figure(figsize=(7.2, 7.2))
    ax = plt.subplot(111, polar=True)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([])

    rticks = np.arange(rmin, rmax + 1e-9, 0.1)
    rticks = np.round(rticks, 2)
    ax.set_yticks(rticks)
    ax.set_yticklabels([f"{x:.1f}" for x in rticks], fontsize=10)
    ax.set_ylim(rmin, rmax)

    ax.grid(True, alpha=0.35, linewidth=0.8)

    # custom outside axis labels
    label_radius = rmax + 0.07 * (rmax - rmin)

    for angle, label in zip(angles[:-1], labels):
        angle_deg = np.degrees(angle) % 360

        # top: horizontal
        if 315 <= angle_deg or angle_deg < 45:
            ha = "center"
            va = "bottom"
            rotation = 0

        # right: vertical
        elif 45 <= angle_deg < 135:
            ha = "left"
            va = "center"
            rotation = -90

        # bottom: horizontal
        elif 135 <= angle_deg < 225:
            ha = "center"
            va = "top"
            rotation = 0

        # left: vertical
        else:  # 225 <= angle_deg < 315
            ha = "right"
            va = "center"
            rotation = 90

        ax.text(
            angle,
            label_radius,
            label,
            fontsize=12,
            ha=ha,
            va=va,
            rotation=rotation,
            rotation_mode="anchor",
        )

    for method in methods:
        vals = []
        for sample, metric, _ in AXIS_ORDER:
            vals.append(float(wide_df.loc[method, (sample, metric)]))
        vals += vals[:1]

        color = COLORS.get(method, "#666666")

        ax.plot(
            angles,
            vals,
            color=color,
            linewidth=1.8,
            label=method_display_name(method),
        )
        ax.fill(
            angles,
            vals,
            color=color,
            alpha=fill_alpha,
        )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.30),
        ncol=3,
        frameon=False,
        fontsize=10,
        columnspacing=0.9,
        handlelength=1.8,
    )

    # fig.tight_layout()
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.92])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # fig.savefig(out_path, dpi=300)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Make a radar plot showing Recall and Precision for PDAC_A and PDAC_B on one figure."
    )
    ap.add_argument("--summary-csv", required=True, help="Input tidy summary CSV, e.g. benchmark/summary/moncada.csv")
    ap.add_argument("--out", default=None, help="Output figure path (.png or .pdf)")
    ap.add_argument("--format", default="png", choices=["png", "pdf"], help="Used only if --out is not given")
    ap.add_argument("--rmin", type=float, default=0.0, help="Radar min radius")
    ap.add_argument("--rmax", type=float, default=1.0, help="Radar max radius")
    ap.add_argument("--fill-alpha", type=float, default=0.06, help="Polygon fill transparency")
    args = ap.parse_args()

    if args.rmin >= args.rmax:
        raise ValueError("--rmin must be smaller than --rmax")

    csv_path = Path(args.summary_csv)
    df = read_summary(csv_path)
    wide_df = prepare_radar_df(df)

    out_path = Path(args.out) if args.out else default_outpath(csv_path, args.format)
    make_figure(
        wide_df=wide_df,
        out_path=out_path,
        rmin=args.rmin,
        rmax=args.rmax,
        fill_alpha=args.fill_alpha,
    )

    print(f"[OK] wrote {out_path.resolve()}")


if __name__ == "__main__":
    main()