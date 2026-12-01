import argparse
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged_csv", required=True, help="Merged CSV produced by eval script (must contain y_true and y_pred)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--out_tsv", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.merged_csv)
    if "y_true" not in df.columns or "y_pred" not in df.columns:
        raise SystemExit(f"[ERR] merged_csv must contain y_true and y_pred. Columns: {df.columns.tolist()}")

    y_true = df["y_true"].astype(int).values
    y_pred = df["y_pred"].astype(int).values

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    out = pd.DataFrame([{
        "dataset": args.dataset,
        "sample": args.sample,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "accuracy": float(acc),
        "n": int(len(df)),
        "truth_malignant_frac": float(y_true.mean()),
        "pred_malignant_frac": float(y_pred.mean()),
    }])
    out.to_csv(args.out_tsv, sep="\t", index=False)
    print("Wrote:", args.out_tsv)

if __name__ == "__main__":
    main()
