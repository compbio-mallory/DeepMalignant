#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---- constants ----
METRICS = ["precision", "recall", "f1"]

CONFIG_ORDER = [
    "baseline",
    "heads=2",
    "heads=4",
    "latent=32",
    "latent=8",
    "lr=1e-4",
    "lr=1e-2",
]

COLORS = {
    "baseline":  "#377eb8",
    "heads=2":   "#4daf4a",
    "heads=4":   "#e41a1c",
    "latent=32": "#984ea3",
    "latent=8":  "#ff7f00",
    "lr=1e-4":   "#a65628",
    "lr=1e-2":   "#f781bf",
}

BAR_WIDTH = 0.11


def read_summary(tsv: Path) -> pd.DataFrame:
    df = pd.read_csv(tsv, sep="\t", na_values=["NA", "NaN", "nan"])

    required = {
        "dataset", "sample", "setting_tag", "hidden1", "hidden2", "heads", "lr",
        "precision", "recall", "f1"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {tsv}: {sorted(missing)}")

    return df.copy()


def config_key(setting_tag: str) -> str:
    if setting_tag.startswith("ht_base_") or setting_tag.startswith("ht_heads_1_"):
        return "baseline"
    if setting_tag.startswith("ht_heads_2_"):
        return "heads=2"
    if setting_tag.startswith("ht_heads_4_"):
        return "heads=4"
    if setting_tag.startswith("ht_h2_32_"):
        return "latent=32"
    if setting_tag.startswith("ht_h2_8_"):
        return "latent=8"
    if setting_tag.startswith("ht_lr_1e-4_"):
        return "lr=1e-4"
    if setting_tag.startswith("ht_lr_1e-2_"):
        return "lr=1e-2"
    return setting_tag


def config_label(row: pd.Series) -> str:
    # legend style: hidden1,hidden2,heads,lr
    return f"{int(row['hidden1'])},{int(row['hidden2'])},{int(row['heads'])},{row['lr']:.0e}"


def aggregate_configs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["config"] = df["setting_tag"].map(config_key)

    # baseline and heads=1 are the same setting; keep baseline only
    df = df.loc[~df["setting_tag"].str.startswith("ht_heads_1_")].copy()

    grouped = (
        df.groupby("config", as_index=False)
          .agg({
              "hidden1": "first",
              "hidden2": "first",
              "heads": "first",
              "lr": "first",
              "precision": "mean",
              "recall": "mean",
              "f1": "mean",
          })
    )

    grouped["legend_label"] = grouped.apply(config_label, axis=1)
    grouped["config"] = pd.Categorical(grouped["config"], categories=CONFIG_ORDER, ordered=True)
    grouped = grouped.sort_values("config").reset_index(drop=True)
    return grouped


def draw_plot(df_plot: pd.DataFrame, out: Path, title: str):
    plt.style.use("seaborn-v0_8")
    fig, ax = plt.subplots(figsize=(11.5, 6.8))

    x = np.arange(len(METRICS)) * 1.8
    n_cfg = len(df_plot)
    offsets = (np.arange(n_cfg) - (n_cfg - 1) / 2.0) * BAR_WIDTH

    for i, row in df_plot.iterrows():
        vals = [row["precision"], row["recall"], row["f1"]]
        ax.bar(
            x + offsets[i],
            vals,
            width=BAR_WIDTH,
            color=COLORS[str(row["config"])],
            label=row["legend_label"],
        )

    ax.set_xticks(x, ["Precision", "Recall", "F1"], fontsize=12)
    ax.set_ylabel("Value", fontsize=12)
    ax.set_xlabel("Metric", fontsize=12)
    ax.set_title(title, fontsize=13, pad=10)

    ax.set_ylim(0.85, 1.01)
    ax.grid(axis="y", alpha=0.25, linestyle=":", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.legend(
        loc="upper center",
        ncol=3,
        frameon=True,
        bbox_to_anchor=(0.5, 0.98),
        title="hidden1,hidden2,heads,lr",
        fontsize=10,
        title_fontsize=10,
        handlelength=1.4,
        columnspacing=1.2,
    )

    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.84])

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.1)
    print(f"[OK] wrote {out.resolve()}")


def main():
    ap = argparse.ArgumentParser(
        description="Grouped metric plot for Gao2021 hyperparameter tuning."
    )
    ap.add_argument(
        "--summary",
        required=True,
        help="Aggregated TSV containing sample-level metrics",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Output figure path (.png or .pdf)",
    )
    ap.add_argument(
        "--title",
        default=" ",
        help="Plot title",
    )
    ap.add_argument(
        "--out-tsv",
        default=None,
        help="Optional TSV for averaged values used in the figure",
    )
    args = ap.parse_args()

    df = read_summary(Path(args.summary))
    df_plot = aggregate_configs(df)

    print(df_plot[[
        "config", "legend_label", "precision", "recall", "f1"
    ]].to_string(index=False))

    if args.out_tsv:
        out_tsv = Path(args.out_tsv)
        out_tsv.parent.mkdir(parents=True, exist_ok=True)
        df_plot.to_csv(out_tsv, sep="\t", index=False)
        print(f"[OK] wrote {out_tsv.resolve()}")

    draw_plot(df_plot, Path(args.out), args.title)


if __name__ == "__main__":
    main()