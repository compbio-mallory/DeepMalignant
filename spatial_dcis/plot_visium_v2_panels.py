#!/usr/bin/env python
"""DeepMalignant v2 (seed 42) panels + metrics for the 8 revision Visium sections.

For each section: one image per panel (DeepMalignant, constant edge), tumor/normal colors only,
no title/axes, so they replace panels A-B in the Illustrator files. Metrics are computed on the
pathologist-labelled spots (evaluation_label Malignant/Normal; Excluded ignored), tumor = positive,
and written to metrics_v2_seed42.tsv; the "Precision .. Recall .. F1 .." line for each panel title
is printed.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
REV = ROOT / "gr_revision1"
DATA = ROOT / "datasets/visium_r3q6"
TAG = "autocall2_centerNone_v1"
TUMOR, NORMAL = "#f57e20", "#2077b5"

SECTIONS = {  # results dir -> spatial folder
    "crc_sn048_a121573_rep1": DATA / "crc_annotated/extracted/sample/SN048_A121573_Rep1/spatial",
    "crc_sn048_a121573_rep2": DATA / "crc_annotated/extracted/sample/SN048_A121573_Rep2/spatial",
    "crc_sn048_a416371_rep1": DATA / "crc_annotated/extracted/sample/SN048_A416371_Rep1/spatial",
    "crc_sn048_a416371_rep2": DATA / "crc_annotated/extracted/sample/SN048_A416371_Rep2/spatial",
    "crc_sn123_a595688_rep1": DATA / "crc_annotated/extracted/sample/SN123_A595688_Rep1/spatial",
    "crc_sn123_a938797_rep1_x": DATA / "crc_annotated/extracted/sample/SN123_A938797_Rep1_X/spatial",
    "tls_kc3": DATA / "tls_kidney_lung/extracted/TLS_VISIUM_USZ/10x_Visium/KC3/spatial",
    "tls_lc2": DATA / "tls_kidney_lung/extracted/TLS_VISIUM_USZ/10x_Visium/LC2/spatial",
}
COLS = ["cell_name", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]


def positions(d):
    d = Path(d)
    if (d / "tissue_positions.csv").exists():
        df = pd.read_csv(d / "tissue_positions.csv")
        df.columns = COLS
    else:
        df = pd.read_csv(d / "tissue_positions_list.csv", header=None, names=COLS)
    df["cell_name"] = df["cell_name"].astype(str)
    return df[df["in_tissue"].astype(int) == 1].set_index("cell_name")


def calls(run_dir):
    pc = pd.read_csv(Path(run_dir) / f"run.{TAG}.per_cell.tsv", sep="\t")
    tumor = {int(x) for x in (Path(run_dir) / f"run.{TAG}.tumor_clusters.txt").read_text().split()}
    return pd.Series(pc["cluster"].isin(tumor).values, index=pc["cell_name"].astype(str))


def metrics(pred, truth):
    shared = pred.index.intersection(truth.index)
    p, t = pred.loc[shared].astype(bool), truth.loc[shared].astype(bool)
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return len(shared), tp, fp, fn, prec, rec, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="42")
    ap.add_argument("--point_size", type=float, default=8.0)
    ap.add_argument("--size_in", type=float, default=6.0)
    ap.add_argument("--out", default=str(REV / "results/visium_v2/plots"))
    ap.add_argument("--sections", default=",".join(SECTIONS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for sec in a.sections.split(","):
        pos = positions(SECTIONS[sec])
        ann = pd.read_csv(REV / "results/visium_r3q6" / sec / "pathologist_annotations.tsv", sep="\t", index_col=0)
        ann.index = ann.index.astype(str)
        lab = ann["evaluation_label"].astype(str)
        truth = lab[lab.isin(["Tumor", "Malignant", "Normal"])].isin(["Tumor", "Malignant"])
        for variant, name in [("v2", "deepmalignant"), ("v2const", "constant")]:
            c = calls(REV / "results/visium_v2" / variant / sec / f"seed_{a.seed}")
            shared = pos.index.intersection(c.index)
            if len(shared) < 0.9 * len(c):
                raise SystemExit(f"{sec}/{name}: only {len(shared)}/{len(c)} called spots have coordinates; "
                                 f"check barcode format, e.g. {list(c.index[:2])} vs {list(pos.index[:2])}")
            p, t = pos.loc[shared], c.loc[shared].values
            xr, yr = p["pxl_col"].max() - p["pxl_col"].min(), p["pxl_row"].max() - p["pxl_row"].min()
            fig, ax = plt.subplots(figsize=(a.size_in, a.size_in * yr / xr))
            ax.scatter(p["pxl_col"][~t], p["pxl_row"][~t], s=a.point_size, c=NORMAL, linewidths=0)
            ax.scatter(p["pxl_col"][t], p["pxl_row"][t], s=a.point_size, c=TUMOR, linewidths=0)
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.axis("off")
            stem = out / f"{sec}_{name}_seed{a.seed}"
            fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
            fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)
            n, tp, fp, fn, prec, rec, f1 = metrics(c, truth)
            rows.append([sec, name, len(c), int(t.sum()), n, tp, fp, fn, prec, rec, f1,
                         f"Precision {prec:.2f} Recall {rec:.2f} F1 {f1:.2f}"])
    m = pd.DataFrame(rows, columns=["section", "panel", "called_spots", "called_tumor", "n_labelled_eval",
                                    "TP", "FP", "FN", "precision", "recall", "F1", "title"])
    m.to_csv(out / f"metrics_v2_seed{a.seed}.tsv", sep="\t", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(m.drop(columns="title").round(4).to_string(index=False))
    print("\nPanel titles:")
    for _, r in m.iterrows():
        print(f"  {r.section:26s} {r.panel:14s} {r.title}")
    print(f"\nPanels + metrics in {out}/")


if __name__ == "__main__":
    main()
