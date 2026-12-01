#!/usr/bin/env python3
import os
import glob
import pandas as pd

ROOT = "/gpfs/research/fangroup/pb25e/malignant"

DATASETS = {
    "lee2020": {
        "pred_dir": f"{ROOT}/benchmark/precancell/per_sample/results/lee2020",
        "cells_dir": f"{ROOT}/datasets/lee_et_al_2020/splits_lee2020/cells_csv",
    },
    "moncada2020": {
        "pred_dir": f"{ROOT}/benchmark/precancell/per_sample/results/moncada2020",
        "cells_dir": f"{ROOT}/datasets/moncada_et_al_2020/splits_moncada2020/cells_csv",
    },
    "olalekan2021": {
        "pred_dir": f"{ROOT}/benchmark/precancell/per_sample/results/olalekan2021",
        "cells_dir": f"{ROOT}/datasets/olalekan_2021/splits_olalekan2021/cells_csv",
    },
}

def is_tumor(x: str) -> bool:
    s = str(x).strip().lower()
    return any(tok in s for tok in ["malignant", "tumor", "tumour", "cancer"])

def load_pred(path):
    df = pd.read_csv(path, sep=r"\s+|\t+", engine="python")
    df = df[["Sample", "pred_label"]].copy()
    df["y_pred"] = df["pred_label"].astype(str).str.lower().map({"cancer": 1, "non_cancer": 0, "non-cancer": 0})
    return df

def load_truth(path):
    df = pd.read_csv(path)
    df = df[["cell_name", "cell_type"]].copy()
    df.columns = ["Sample", "cell_type"]
    df["y_true"] = df["cell_type"].apply(is_tumor).astype(int)
    return df

def metrics(pred, truth):
    m = pred.merge(truth, on="Sample", how="inner")
    TP = int(((m.y_true == 1) & (m.y_pred == 1)).sum())
    FP = int(((m.y_true == 0) & (m.y_pred == 1)).sum())
    FN = int(((m.y_true == 1) & (m.y_pred == 0)).sum())
    TN = int(((m.y_true == 0) & (m.y_pred == 0)).sum())
    precision = TP / (TP + FP) if TP + FP else 0.0
    recall = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    acc = (TP + TN) / (TP + FP + FN + TN) if TP + FP + FN + TN else 0.0
    return {
        "n_matched": int(m.shape[0]),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "n_true_tumor": int((m.y_true == 1).sum()),
        "n_true_normal": int((m.y_true == 0).sum()),
    }

rows = []
for ds, cfg in DATASETS.items():
    for pred_path in sorted(glob.glob(os.path.join(cfg["pred_dir"], "*.precancell.tsv"))):
        sample = os.path.basename(pred_path).replace(".precancell.tsv", "")
        cells_path = os.path.join(cfg["cells_dir"], f"Cells.sample_{sample}.csv")
        if not os.path.exists(cells_path):
            print(f"[WARN] missing cells for {ds}/{sample}: {cells_path}")
            continue
        pred = load_pred(pred_path)
        truth = load_truth(cells_path)
        row = {"dataset": ds, "sample": sample, "pred_path": pred_path, "cells_path": cells_path}
        row.update(metrics(pred, truth))
        rows.append(row)

df = pd.DataFrame(rows).sort_values(["dataset", "sample"])
out_dir = f"{ROOT}/benchmark/precancell/per_sample/results"
out_tsv = f"{out_dir}/precancell_per_sample_metrics_lee_moncada_olalekan.tsv"
out_csv = f"{out_dir}/precancell_per_sample_metrics_lee_moncada_olalekan.csv"
df.to_csv(out_tsv, sep="\t", index=False)
df.to_csv(out_csv, index=False)

print(f"Wrote:\n  {out_tsv}\n  {out_csv}\n")
print(df[["dataset","sample","precision","recall","f1","accuracy","TP","FP","FN","TN","n_matched"]].to_string(index=False))
