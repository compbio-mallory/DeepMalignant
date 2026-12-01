#!/usr/bin/env python3
import os
import pandas as pd

def is_malignant_celltype(x: str) -> bool:
    s = str(x).strip().lower()
    return any(tok in s for tok in ["malignant", "tumor", "tumour", "cancer"])

def load_pred(pred_path: str) -> pd.DataFrame:
    # PreCanCell output is whitespace/tab separated; "Sample" and "pred_label" columns
    pred = pd.read_csv(pred_path, sep=r"\s+|\t+", engine="python")
    if "Sample" not in pred.columns or "pred_label" not in pred.columns:
        raise ValueError(f"{pred_path}: expected columns Sample and pred_label. Got {list(pred.columns)}")
    pred = pred[["Sample", "pred_label"]].copy()
    pred["y_pred"] = pred["pred_label"].astype(str).str.strip().str.lower().map(
        {"cancer": 1, "non_cancer": 0, "non-cancer": 0}
    )
    if pred["y_pred"].isna().any():
        bad = pred[pred["y_pred"].isna()]["pred_label"].value_counts().to_dict()
        raise ValueError(f"{pred_path}: unrecognized pred_label values: {bad}")
    return pred

def load_truth(cells_path: str) -> pd.DataFrame:
    cells = pd.read_csv(cells_path)
    if "cell_name" not in cells.columns or "cell_type" not in cells.columns:
        raise ValueError(f"{cells_path}: expected columns cell_name and cell_type. Got {list(cells.columns)}")
    truth = cells[["cell_name", "cell_type"]].copy()
    truth.columns = ["Sample", "cell_type"]
    truth["y_true"] = truth["cell_type"].apply(is_malignant_celltype).astype(int)
    return truth

def compute_metrics(pred: pd.DataFrame, truth: pd.DataFrame) -> dict:
    merged = pred.merge(truth, on="Sample", how="inner")
    if merged.empty:
        return {"n_matched": 0}

    y_true = merged["y_true"].to_numpy()
    y_pred = merged["y_pred"].to_numpy()

    TP = int(((y_true == 1) & (y_pred == 1)).sum())
    FP = int(((y_true == 0) & (y_pred == 1)).sum())
    FN = int(((y_true == 1) & (y_pred == 0)).sum())
    TN = int(((y_true == 0) & (y_pred == 0)).sum())

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc       = (TP + TN) / (TP + FP + FN + TN) if (TP + FP + FN + TN) > 0 else 0.0

    return {
        "n_matched": int(merged.shape[0]),
        "n_true_tumor": int((y_true == 1).sum()),
        "n_true_normal": int((y_true == 0).sum()),
        "n_pred_tumor": int((y_pred == 1).sum()),
        "n_pred_normal": int((y_pred == 0).sum()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
    }

def main():
    # Paths
    base = "/gpfs/research/fangroup/pb25e/malignant"
    pred_root = f"{base}/benchmark/precancell/per_sample/results"
    gao_cells_root = f"{base}/datasets/gao_et_al_2021/splits_gao2021/cells_csv"
    qian_cells_root = f"{base}/datasets/qian_et_al_2020/splits_qian2020/cells_csv"

    gao_samples = ["DCIS1", "TNBC1", "TNBC2", "TNBC3"]
    qian_samples = ["42", "43", "47", "49", "51", "53", "54"]

    rows = []

    # Gao
    for sid in gao_samples:
        pred_path = f"{pred_root}/gao2021/{sid}.precancell.tsv"
        cells_path = f"{gao_cells_root}/Cells.sample_{sid}.csv"
        if not os.path.exists(pred_path):
            print(f"[WARN] missing pred: {pred_path}")
            continue
        if not os.path.exists(cells_path):
            print(f"[WARN] missing cells: {cells_path}")
            continue
        pred = load_pred(pred_path)
        truth = load_truth(cells_path)
        m = compute_metrics(pred, truth)
        m.update({"dataset": "gao2021", "sample": sid, "pred_path": pred_path, "cells_path": cells_path})
        rows.append(m)

    # Qian
    for sid in qian_samples:
        pred_path = f"{pred_root}/qian2020/sample_{sid}.precancell.tsv"
        cells_path = f"{qian_cells_root}/Cells.sample_{sid}.csv"
        if not os.path.exists(pred_path):
            print(f"[WARN] missing pred: {pred_path}")
            continue
        if not os.path.exists(cells_path):
            print(f"[WARN] missing cells: {cells_path}")
            continue
        pred = load_pred(pred_path)
        truth = load_truth(cells_path)
        m = compute_metrics(pred, truth)
        m.update({"dataset": "qian2020", "sample": f"sample_{sid}", "pred_path": pred_path, "cells_path": cells_path})
        rows.append(m)

    out_dir = f"{base}/benchmark/precancell/per_sample/results"
    os.makedirs(out_dir, exist_ok=True)

    df = pd.DataFrame(rows)
    # nice column order
    cols = [
        "dataset","sample",
        "n_matched","n_true_tumor","n_true_normal","n_pred_tumor","n_pred_normal",
        "precision","recall","f1","accuracy",
        "TP","FP","FN","TN",
        "pred_path","cells_path"
    ]
    df = df[cols].sort_values(["dataset","sample"])

    out_tsv = f"{out_dir}/precancell_per_sample_metrics.tsv"
    out_csv = f"{out_dir}/precancell_per_sample_metrics.csv"
    df.to_csv(out_tsv, sep="\t", index=False)
    df.to_csv(out_csv, index=False)

    print(f"Wrote:\n  {out_tsv}\n  {out_csv}\n")
    # print a compact view
    print(df[["dataset","sample","precision","recall","f1","accuracy","TP","FP","FN","TN","n_matched"]].to_string(index=False))

if __name__ == "__main__":
    main()
