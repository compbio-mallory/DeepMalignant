#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scanpy as sc

from ikarus import classifier


def sanitize_X_inplace(adata, clip=50.0):
    """
    Prevent scanpy HVG overflow (expm1) by removing NaN/Inf and clipping huge values.
    Works for dense or sparse adata.X.

    Why needed: your data has X max ~6456, and scanpy's HVG (seurat flavor)
    uses expm1 internally, which overflows for large inputs and creates inf.
    """
    X = adata.X

    if sp.issparse(X):
        data = X.data
        if data is None or data.size == 0:
            return

        # Replace NaN/Inf with 0
        bad = ~np.isfinite(data)
        if bad.any():
            data[bad] = 0.0

        # Clip extreme values to avoid expm1 overflow
        data[:] = np.clip(data, -clip, clip)

    else:
        X = np.asarray(X)

        bad = ~np.isfinite(X)
        if bad.any():
            X[bad] = 0.0

        X = np.clip(X, -clip, clip)
        adata.X = X


def ensure_gene_symbol(adata):
    """
    IKARUS expects adata.var['gene_symbol'].
    If missing, use var_names (common case).
    """
    if "gene_symbol" not in adata.var.columns:
        adata.var["gene_symbol"] = adata.var_names.astype(str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--signatures_gmt", required=True)
    ap.add_argument("--model_path", required=True)

    # knobs (optional)
    ap.add_argument("--clip", type=float, default=50.0,
                    help="Clip adata.X to [-clip, clip] to avoid HVG overflow (default: 50)")
    ap.add_argument("--write_sanitized_h5ad", action="store_true",
                    help="If set, also write a sanitized copy of input h5ad into outdir/name/")
    args = ap.parse_args()

    outdir = Path(args.outdir) / args.name
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] reading h5ad: {args.h5ad}")
    adata = sc.read_h5ad(args.h5ad)

    # Required by IKARUS:
    ensure_gene_symbol(adata)

    # Prevent scanpy HVG overflow (your X max is huge):
    sanitize_X_inplace(adata, clip=args.clip)

    if args.write_sanitized_h5ad:
        sanitized_path = outdir / "adata_sanitized.h5ad"
        adata.write(sanitized_path)
        print(f"[INFO] wrote sanitized h5ad: {sanitized_path}")

    print("[INFO] init IKARUS...")
    model = classifier.Ikarus(signatures_gmt=args.signatures_gmt, out_dir=str(outdir))
    model.load_core_model(args.model_path)

    print("[INFO] predicting...")
    _ = model.predict(adata, args.name, save=True)

    # Optional but matches tutorial + useful for plots
    print("[INFO] computing UMAP...")
    _ = model.get_umap(adata, args.name, save=True)

    print("[INFO] DONE. Results in:", outdir)


if __name__ == "__main__":
    main()