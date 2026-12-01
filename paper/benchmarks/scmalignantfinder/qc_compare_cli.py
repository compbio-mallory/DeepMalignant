#!/usr/bin/env python3
import argparse
import scanpy as sc
import pandas as pd
import numpy as np

def sdiv(a, b):
    return float(a) / float(b) if b else float("nan")

def main():
    ap = argparse.ArgumentParser(description="QC compare scMalignantFinder predictions vs ground truth cell_type")
    ap.add_argument("--h5ad", required=True, help="Input .h5ad that already contains scMalignantFinder outputs")
    ap.add_argument("--truth_col", default="cell_type", help="Truth label column in adata.obs (default: cell_type)")
    ap.add_argument("--pos_label", default="Malignant", help="Positive class label in truth_col (default: Malignant)")
    ap.add_argument("--pred_col", default="scMalignantFinder_prediction", help="Prediction label column (default: scMalignantFinder_prediction)")
    ap.add_argument("--pred_pos_label", default="Malignant", help="Positive class label in pred_col (default: Malignant)")
    ap.add_argument("--show_crosstab", action="store_true", help="Print crosstab by truth_col")
    args = ap.parse_args()

    adata = sc.read_h5ad(args.h5ad)

    if args.truth_col not in adata.obs.columns:
        raise SystemExit(f"Truth column '{args.truth_col}' not found in obs. Available: {list(adata.obs.columns)}")
    if args.pred_col not in adata.obs.columns:
        raise SystemExit(f"Pred column '{args.pred_col}' not found in obs. Available: {list(adata.obs.columns)}")

    truth = adata.obs[args.truth_col].astype(str).eq(args.pos_label).to_numpy()
    pred  = adata.obs[args.pred_col].astype(str).eq(args.pred_pos_label).to_numpy()

    tp = int(np.sum(truth & pred))
    fp = int(np.sum((~truth) & pred))
    fn = int(np.sum(truth & (~pred)))
    tn = int(np.sum((~truth) & (~pred)))

    precision = sdiv(tp, tp + fp)
    recall    = sdiv(tp, tp + fn)
    accuracy  = sdiv(tp + tn, tp + tn + fp + fn)
    f1        = sdiv(2 * tp, 2 * tp + fp + fn)

    print("File:", args.h5ad)
    print("obs columns:", list(adata.obs.columns))

    if args.show_crosstab:
        ct = pd.crosstab(adata.obs[args.truth_col], adata.obs[args.pred_col])
        print(f"\nCrosstab: {args.truth_col} vs {args.pred_col}")
        print(ct)

    print(f"\nTP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"Precision: {precision:.4f}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"Recall:    {recall:.4f}")

if __name__ == "__main__":
    main()