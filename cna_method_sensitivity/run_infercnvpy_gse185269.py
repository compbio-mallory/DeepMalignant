#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmread
from scipy.sparse import save_npz
import anndata as ad
import infercnvpy as cnv

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant/gr_revision1")
INPUT = ROOT / "results/gse185269/inputs"
WORK = ROOT / "results/sensitivity_cna_methods/gse185269"
OUT = WORK / "infercnvpy"
OUT.mkdir(parents=True, exist_ok=True)

print("=== GSE185269 inferCNVpy ===", flush=True)

# Load original RNA inputs (genes x cells)
genes = pd.read_csv(
    INPUT / "GSE185269_Genes.txt",
    header=None
)[0].astype(str).tolist()

cells = pd.read_csv(
    INPUT / "GSE185269_Cells.csv"
)["cell_name"].astype(str).tolist()

X = mmread(INPUT / "GSE185269_RNA.mtx").tocsr()

assert X.shape == (len(genes), len(cells))
assert len(cells) == 1210
assert len(set(genes)) == len(genes)
assert len(set(cells)) == len(cells)

# Reuse precisely the existing CopyKAT cell cohort
target = pd.read_csv(
    INPUT / "GSE185269_CopyKAT_CNA_cells_by_bins.csv",
    usecols=[0]
).iloc[:, 0].astype(str).tolist()

assert len(target) == 1201
assert len(set(target)) == 1201
assert set(target).issubset(set(cells))

cell_pos = {c: i for i, c in enumerate(cells)}
X = X[:, [cell_pos[c] for c in target]].T.tocsr()

print("Selected cells:", X.shape[0], flush=True)

# Load matching hg38 autosomal coordinates
ann = pd.read_csv(
    WORK / "annotations/infercna_hg38_genes.tsv",
    sep="\t"
)

ann["symbol"] = ann["symbol"].astype(str)
assert ann["symbol"].is_unique

ann = ann.set_index("symbol").reindex(genes)

valid = (
    ann["chromosome_name"].notna()
    & ann["start_position"].notna()
    & ann["end_position"].notna()
)

X = X[:, valid.to_numpy()].tocsr()
gene_names = np.asarray(genes)[valid.to_numpy()]
ann = ann.loc[valid].copy()

# Remove unexpressed genes
expressed = np.asarray(X.sum(axis=0)).ravel() > 0
X = X[:, expressed].tocsr()
ann = ann.iloc[np.flatnonzero(expressed)].copy()
gene_names = gene_names[expressed]

assert X.shape[0] == 1201
assert X.shape[1] >= 1000

print("Matched expressed genes:", X.shape[1], flush=True)

# CP10k + log1p normalization, without gene-wise scaling
library = np.asarray(X.sum(axis=1)).ravel()
assert np.all(np.isfinite(library))
assert np.all(library > 0)

X = X.multiply((1e4 / library)[:, None]).tocsr()
X = X.astype(np.float32)
X.data = np.log1p(X.data)

# Construct AnnData
adata = ad.AnnData(
    X=X,
    obs=pd.DataFrame(index=pd.Index(target, name="cell_name")),
    var=pd.DataFrame(index=pd.Index(gene_names, name="gene"))
)

adata.var["chromosome"] = ann["chromosome_name"].astype(str).to_numpy()
adata.var["start"] = ann["start_position"].astype(int).to_numpy()
adata.var["end"] = ann["end_position"].astype(int).to_numpy()

assert adata.obs_names.is_unique
assert adata.var_names.is_unique

print("Running inferCNVpy...", flush=True)

cnv.tl.infercnv(
    adata,
    reference_key=None,
    window_size=100,
    step=10,
    lfc_clip=3,
    dynamic_threshold=1.5,
    exclude_chromosomes=("chrX", "chrY"),
    n_jobs=8,
    key_added="cnv",
    inplace=True
)

C = adata.obsm["X_cnv"]

if sp.issparse(C):
    C = C.tocsr()
    save_npz(OUT / "GSE185269_infercnvpy_native.npz", C)
    C = C.toarray()
else:
    C = np.asarray(C)

C = C.astype(np.float32)

assert C.shape[0] == len(target)
assert C.shape[1] > 0
assert np.isfinite(C).all()
assert list(adata.obs_names) == target

print("CNA shape:", C.shape, flush=True)
print("CNA range:", float(C.min()), float(C.max()), flush=True)

# Save numeric native CNA matrix before CSV export
np.savez_compressed(
    OUT / "GSE185269_infercnvpy_native_arrays.npz",
    cna=C,
    cells=np.asarray(target)
)

# Export CNA matrix compatible with existing graph builder
features = [f"infercnvpy_bin_{i:05d}"
            for i in range(1, C.shape[1] + 1)]

df = pd.DataFrame(C, columns=features)
df.insert(0, "cell_name", target)

df.to_csv(
    OUT / "GSE185269_infercnvpy_CNA_cells_by_bins.csv",
    index=False
)

with open(OUT / "GSE185269_infercnvpy_metadata.json", "w") as f:
    json.dump(
        {
            "n_cells": len(target),
            "n_expression_genes": X.shape[1],
            "n_cna_features": C.shape[1],
            "reference_key": None,
            "window_size": 100,
            "step": 10,
            "lfc_clip": 3,
            "dynamic_threshold": 1.5,
            "genome": "hg38",
            "chromosome_positions": {
                str(k): int(v)
                for k, v in adata.uns["cnv"]["chr_pos"].items()
            }
        },
        f,
        indent=2
    )

print("=== inferCNVpy completed successfully ===", flush=True)
