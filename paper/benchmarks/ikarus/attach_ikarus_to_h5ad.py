#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd
import scanpy as sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad_in", required=True)
    ap.add_argument("--prediction_csv", required=True)
    ap.add_argument("--h5ad_out", required=True)

    ap.add_argument("--pred_col", default="final_pred",
                    help="Column in prediction.csv to attach (default: final_pred)")
    ap.add_argument("--out_obs_col", default="ikarus_final_pred",
                    help="obs column name to create (default: ikarus_final_pred)")

    ap.add_argument("--mode", choices=["auto", "by_index", "by_order"], default="auto",
                    help="How to align predictions to cells. "
                         "auto: try by_index then fall back to by_order. "
                         "by_index: match prediction index to obs_names. "
                         "by_order: attach row-by-row (requires same length).")
    args = ap.parse_args()

    adata = sc.read_h5ad(args.h5ad_in)
    pred = pd.read_csv(args.prediction_csv, index_col=0)

    if args.pred_col not in pred.columns:
        raise SystemExit(f"Missing pred_col '{args.pred_col}' in {args.prediction_csv}. "
                         f"Available: {list(pred.columns)}")

    # --- try to align ---
    attached = False

    if args.mode in ("auto", "by_index"):
        common = adata.obs_names.intersection(pred.index.astype(str))
        # Also try raw pred.index (may already be str)
        if len(common) == 0 and pred.index.dtype != object:
            pass

        if len(common) > 0:
            # align by matching IDs
            pred_idx = pred.index.astype(str)
            pred2 = pred.copy()
            pred2.index = pred_idx
            adata = adata[common].copy()
            adata.obs[args.out_obs_col] = pred2.loc[common, args.pred_col].astype(str).values
            attached = True

    if (not attached) and args.mode in ("auto", "by_order"):
        if len(pred) != adata.n_obs:
            raise SystemExit(
                f"Cannot attach by order: prediction rows ({len(pred)}) != h5ad cells ({adata.n_obs}). "
                f"Try ensuring same input h5ad used for prediction."
            )

        # Attach by row order
        adata.obs[args.out_obs_col] = pred[args.pred_col].astype(str).to_numpy()
        attached = True

    if not attached:
        raise SystemExit(
            "Failed to attach predictions. "
            "No matching cell IDs and by-order attach not possible. "
            "Use --mode by_order if lengths match."
        )

    Path(args.h5ad_out).parent.mkdir(parents=True, exist_ok=True)
    adata.write(args.h5ad_out)
    print("Wrote:", args.h5ad_out, "with obs col:", args.out_obs_col)


if __name__ == "__main__":
    main()