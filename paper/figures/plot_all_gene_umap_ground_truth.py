import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmread
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
import umap


def load_cells_csv(cells_csv):
    df = pd.read_csv(cells_csv)
    if "cell_name" not in df.columns or "cell_type" not in df.columns:
        raise ValueError(
            f"{cells_csv} must contain columns 'cell_name' and 'cell_type'. "
            f"Found columns: {list(df.columns)}"
        )
    df["cell_name"] = df["cell_name"].astype(str)
    df["cell_type"] = df["cell_type"].fillna("").astype(str)
    return df


def read_lines(path):
    with open(path, "r") as f:
        return [x.strip() for x in f if x.strip()]


def strip_quotes(x):
    x = str(x).strip()
    if len(x) >= 2 and ((x[0] == '"' and x[-1] == '"') or (x[0] == "'" and x[-1] == "'")):
        x = x[1:-1]
    return x.strip()


def load_expression_matrix(mtx_path, genes_txt, cells_df):
    genes_raw = read_lines(genes_txt)
    genes = [strip_quotes(g) for g in genes_raw]
    G = len(genes)
    N = len(cells_df)

    X = mmread(mtx_path)
    if not sp.isspmatrix(X):
        X = sp.csr_matrix(X)
    X = X.tocsr()

    if X.shape == (G, N):
        X = X.T.tocsr()
    elif X.shape == (N, G):
        X = X.tocsr()
    else:
        raise ValueError(
            f"MTX shape {X.shape} does not match Genes.txt ({G}) and Cells.csv ({N}). "
            f"Expected (G,N) or (N,G)."
        )

    X = X.toarray().astype(np.float32)
    return X, genes


def filter_variable_genes(X, min_var=1e-8):
    var = X.var(axis=0)
    keep = var > min_var
    if keep.sum() == 0:
        raise ValueError("No variable genes remained after variance filtering.")
    return X[:, keep], keep


def zscore_by_gene(X):
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd < 1e-6] = 1.0
    Z = (X - mu) / sd
    return Z.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells_csv", required=True, help="Use CNA-intersection cells csv")
    ap.add_argument("--genes_txt", required=True)
    ap.add_argument("--mtx", required=True)
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--out_tsv", default=None, help="Optional output TSV with UMAP coordinates")
    ap.add_argument("--title", required=True)
    ap.add_argument("--n_neighbors", type=int, default=15)
    ap.add_argument("--min_dist", type=float, default=0.3)
    ap.add_argument("--metric", default="euclidean")
    ap.add_argument("--pca_dim", type=int, default=20)
    args = ap.parse_args()

    cells_df = load_cells_csv(args.cells_csv)
    print(f"[INFO] Using cells from CNA-intersection csv: n={len(cells_df)}")

    X, genes = load_expression_matrix(args.mtx, args.genes_txt, cells_df)
    X, keep_mask = filter_variable_genes(X)
    kept_genes = int(keep_mask.sum())
    print(f"[INFO] Using all variable genes: n={kept_genes}")

    X_z = zscore_by_gene(X)

    pca_dim = min(args.pca_dim, X_z.shape[1], max(2, X_z.shape[0] - 1))
    X_pca = PCA(n_components=pca_dim, random_state=42).fit_transform(X_z)

    reducer = umap.UMAP(
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        metric=args.metric,
        random_state=42,
    )
    emb = reducer.fit_transform(X_pca)

    gt_is_tumor = cells_df["cell_type"].str.strip().eq("Malignant")

    plot_df = pd.DataFrame({
        "cell_name": cells_df["cell_name"].values,
        "cell_type": cells_df["cell_type"].values,
        "gt_is_tumor": gt_is_tumor.astype(int).values,
        "gt_label": np.where(gt_is_tumor.values, "Tumor", "Normal"),
        "UMAP1": emb[:, 0],
        "UMAP2": emb[:, 1],
    })

    plt.figure(figsize=(6.5, 5.5))

    tumor = plot_df["gt_is_tumor"] == 1
    normal = ~tumor

    plt.scatter(
        plot_df.loc[normal, "UMAP1"],
        plot_df.loc[normal, "UMAP2"],
        s=10,
        alpha=0.85,
        label="Normal"
    )
    plt.scatter(
        plot_df.loc[tumor, "UMAP1"],
        plot_df.loc[tumor, "UMAP2"],
        s=10,
        alpha=0.85,
        label="Malignant"
    )

    plt.title(args.title)
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.legend(frameon=False)
    plt.tight_layout()

    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()

    if args.out_tsv is not None:
        out_tsv = Path(args.out_tsv)
        out_tsv.parent.mkdir(parents=True, exist_ok=True)
        plot_df.to_csv(out_tsv, sep="\t", index=False)

    print(f"[OK] wrote {out_png}")
    if args.out_tsv is not None:
        print(f"[OK] wrote {args.out_tsv}")
    print(f"[INFO] cells={len(plot_df)} genes_used={kept_genes} tumor={tumor.sum()} normal={normal.sum()}")


if __name__ == "__main__":
    main()