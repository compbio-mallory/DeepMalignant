#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmwrite

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
BASE = ROOT / "gr_revision1"

RNA = (
    BASE / "data/orthogonal_validation/GSE185269/original_geo"
    / "GSE185269_scONEseq_GBM_RNA_gene_counts_matrix.csv.gz"
)

OUT = BASE / "results/gse185269/inputs"
OUT.mkdir(parents=True, exist_ok=True)

print("Reading original RNA expression", flush=True)

df = pd.read_csv(RNA, index_col=0)

assert df.shape == (50098, 1210)
assert df.index.is_unique
assert df.columns.is_unique

genes = df.index.astype(str).tolist()
cells = df.columns.astype(str).tolist()

X = df.to_numpy(dtype=np.float32)

assert np.isfinite(X).all()
assert (X >= 0).all()

print("Genes:", len(genes))
print("Cells:", len(cells))

# Preserve original RNA matrix orientation:
# genes x cells, matching Genes.txt and Cells.csv.
X_sparse = sp.coo_matrix(X)

print("Nonzero RNA entries:", X_sparse.nnz)

# Preserve fractional estimated counts.
mmwrite(str(OUT / "GSE185269_RNA.mtx"), X_sparse)

with open(OUT / "GSE185269_Genes.txt", "w") as f:
    for gene in genes:
        f.write(gene + "\n")

# Neutral metadata only. No DNA labels.
cells_df = pd.DataFrame({
    "cell_name": cells,
    "cell_type": ["unlabeled"] * len(cells)
})

cells_df.to_csv(
    OUT / "GSE185269_Cells.csv",
    index=False
)

print("\nSaved RNA inputs:")
for name in [
    "GSE185269_RNA.mtx",
    "GSE185269_Genes.txt",
    "GSE185269_Cells.csv",
]:
    path = OUT / name
    print(path, path.stat().st_size, "bytes")

print("\nRNA preparation complete.")
