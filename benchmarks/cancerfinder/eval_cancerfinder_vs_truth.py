import argparse
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_csv", required=True, help="Cancer-Finder output CSV with columns sample,predict")
    ap.add_argument("--cells_csv", required=True, help="Cells.csv containing cell_name and cell_type")
    ap.add_argument("--cell_name_col", default="cell_name")
    ap.add_argument("--cell_type_col", default="cell_type")
    ap.add_argument("--malignant_value", default="Malignant", help="Value in cell_type_col indicating malignant")
    ap.add_argument("--out_csv", default=None, help="Optional: write merged table here")
    args = ap.parse_args()

    pred = pd.read_csv(args.pred_csv)
    if "sample" not in pred.columns or "predict" not in pred.columns:
        raise SystemExit(f"[ERR] pred_csv must have columns sample,predict. Got: {pred.columns.tolist()}")

    # normalize types
    pred["sample"] = pred["sample"].astype(str)
    pred["predict"] = pd.to_numeric(pred["predict"], errors="coerce")

    truth = pd.read_csv(args.cells_csv)
    if args.cell_name_col not in truth.columns or args.cell_type_col not in truth.columns:
        raise SystemExit(f"[ERR] cells_csv must have columns {args.cell_name_col},{args.cell_type_col}. "
                         f"Got: {truth.columns.tolist()}")

    truth[args.cell_name_col] = truth[args.cell_name_col].astype(str)
    truth["_y_true"] = (truth[args.cell_type_col] == args.malignant_value).astype(int)

    # merge on exact id match
    m = pred.merge(truth[[args.cell_name_col, args.cell_type_col, "_y_true"]],
                   left_on="sample", right_on=args.cell_name_col, how="inner")

    # If merge is tiny, try common fallback: strip prefix before first '_' in pred sample ids
    if len(m) < 0.5 * len(pred):
        pred2 = pred.copy()
        pred2["_sample_stripped"] = pred2["sample"].str.split("_", n=1).str[-1]
        m2 = pred2.merge(truth[[args.cell_name_col, args.cell_type_col, "_y_true"]],
                         left_on="_sample_stripped", right_on=args.cell_name_col, how="inner")
        if len(m2) > len(m):
            m = m2
            m["sample"] = m["_sample_stripped"]
            m = m.drop(columns=["_sample_stripped"])

    if len(m) == 0:
        raise SystemExit("[ERR] No overlap between prediction sample IDs and Cells.csv cell_name. "
                         "Check that the IDs match (barcodes/prefixes).")

    y_true = m["_y_true"].astype(int).values
    # treat >=0.5 as malignant if non-binary ever appears
    y_pred = (m["predict"].astype(float).values >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print("=== Coverage ===")
    print(f"pred rows: {len(pred)}")
    print(f"truth rows: {len(truth)}")
    print(f"matched rows: {len(m)}  ({len(m)/len(pred):.3f} of pred)")

    print("\n=== Class balance (matched only) ===")
    print(f"truth malignant fraction: {y_true.mean():.4f}")
    print(f"pred malignant fraction : {y_pred.mean():.4f}")

    print("\n=== Confusion matrix (matched only) ===")
    print(f"TP FP FN TN = {tp} {fp} {fn} {tn}")

    print("\n=== Metrics (matched only) ===")
    print(f"accuracy  = {acc:.4f}")
    print(f"precision = {prec:.4f}")
    print(f"recall    = {rec:.4f}")
    print(f"f1        = {f1:.4f}")

    if args.out_csv:
        m_out = m.copy()
        m_out["y_true"] = y_true
        m_out["y_pred"] = y_pred
        m_out.to_csv(args.out_csv, index=False)
        print(f"\nWrote merged table: {args.out_csv}")

if __name__ == "__main__":
    main()
