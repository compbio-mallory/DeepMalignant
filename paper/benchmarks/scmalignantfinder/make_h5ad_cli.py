#!/usr/bin/env python3
import argparse
import pandas as pd
import scipy.io
import scipy.sparse as sp
import anndata as ad

def read_lines(path: str) -> list[str]:
    with open(path, "r") as f:
        return [x.strip() for x in f if x.strip()]

def main():
    ap = argparse.ArgumentParser(description="Convert MTX + Genes + Cells into AnnData .h5ad")
    ap.add_argument("--mtx", required=True, help="Path to MatrixMarket .mtx (genes x cells)")
    ap.add_argument("--genes", required=True, help="Path to Genes.txt (one gene per line)")
    ap.add_argument("--cells_csv", required=True, help="Path to Cells.csv with cell_name column")
    ap.add_argument("--cell_col", default="cell_name", help="Column in Cells.csv containing barcodes (default: cell_name)")
    ap.add_argument("--cells_txt", default=None,
                    help="Optional: path to a newline-delimited cell list defining the MTX column order. "
                         "If provided, this overrides Cells.csv for obs_names.")
    ap.add_argument("--out_h5ad", required=True, help="Output .h5ad path")
    ap.add_argument("--make_unique_genes", action="store_true", help="Make duplicated gene symbols unique")
    args = ap.parse_args()

    # Load matrix (expected genes x cells)
    X = scipy.io.mmread(args.mtx)
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    else:
        X = X.tocsr()

    # Load genes
    genes = pd.read_csv(args.genes, header=None)[0].astype(str).str.strip().str.strip('"')

    # Load metadata
    meta = pd.read_csv(args.cells_csv)
    if args.cell_col not in meta.columns:
        raise ValueError(f"--cell_col {args.cell_col} not found in Cells.csv columns: {list(meta.columns)[:20]} ...")
    meta = meta.copy()
    meta[args.cell_col] = meta[args.cell_col].astype(str).str.strip()

    # Choose cell list
    if args.cells_txt is not None:
        cells = pd.Index(read_lines(args.cells_txt), dtype="object")
    else:
        cells = pd.Index(meta[args.cell_col].astype(str).tolist(), dtype="object")

    # Sanity checks
    n_rows, n_cols = X.shape
    if len(genes) != n_rows:
        raise ValueError(f"Genes length {len(genes)} != mtx rows {n_rows} (expected genes x cells)")
    if len(cells) != n_cols:
        raise ValueError(f"Cells length {len(cells)} != mtx cols {n_cols} (expected genes x cells)")

    # AnnData expects cells x genes
    adata = ad.AnnData(X=X.T)
    adata.obs_names = cells.tolist()
    adata.var_names = genes.tolist()

    if args.make_unique_genes:
        adata.var_names_make_unique()

    # Join metadata by barcode
    meta = meta.set_index(args.cell_col)
    adata.obs = adata.obs.join(meta, how="left")

    adata.write_h5ad(args.out_h5ad)
    print(f"Wrote: {args.out_h5ad}  shape={adata.shape}")
    print(f"obs columns: {list(adata.obs.columns)}")

if __name__ == "__main__":
    main()