from pathlib import Path
import gzip
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread, mmwrite

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
import sys
SAMPLE = sys.argv[1]
SECTION = sys.argv[2]

SOURCE = (
    ROOT / "datasets/visium_r3q6/tls_kidney_lung/extracted/TLS_VISIUM_USZ/10x_Visium"
    / SECTION
    / "filtered_feature_bc_matrix"
)

BASE = ROOT / "gr_revision1/results/visium_r3q6" / SAMPLE
OUT = BASE / "graph_inputs"
CK = ROOT / "datasets/visium_r3q6" / SAMPLE / "copykat_input"

OUT.mkdir(parents=True, exist_ok=True)
CK.mkdir(parents=True, exist_ok=True)

with gzip.open(SOURCE / "matrix.mtx.gz", "rb") as f:
    mat = mmread(f).tocsr()

features = pd.read_csv(
    SOURCE / "features.tsv.gz",
    sep="\t", header=None
)

barcodes = pd.read_csv(
    SOURCE / "barcodes.tsv.gz",
    sep="\t", header=None
).iloc[:, 0].astype(str).tolist()

assert mat.shape == (len(features), len(barcodes))
assert len(barcodes) == len(set(barcodes))

if features.shape[1] >= 3:
    keep = features.iloc[:, 2].eq("Gene Expression").to_numpy()
else:
    keep = np.ones(len(features), dtype=bool)

mat = mat[keep, :]
genes = features.loc[keep, 1].astype(str).tolist()

# Combine duplicate symbols by summing their counts.
codes, unique_genes = pd.factorize(
    pd.Index(genes), sort=False
)

if len(unique_genes) != len(genes):
    mapper = sparse.csr_matrix(
        (
            np.ones(len(codes), dtype=np.float32),
            (codes, np.arange(len(codes)))
        ),
        shape=(len(unique_genes), len(codes))
    )
    mat = (mapper @ mat).tocsr()
    genes = unique_genes.tolist()

assert mat.shape == (len(genes), len(barcodes))
assert mat.min() >= 0

def write_mtx_gz(path, matrix):
    with gzip.open(path, "wb") as f:
        mmwrite(f, matrix)

write_mtx_gz(
    OUT / "GeneExpression.mtx.gz", mat
)
write_mtx_gz(
    CK / "counts.mtx.gz", mat
)

(OUT / "Genes.txt").write_text(
    "\n".join(genes) + "\n"
)
(CK / "genes.txt").write_text(
    "\n".join(genes) + "\n"
)
(CK / "barcodes.txt").write_text(
    "\n".join(barcodes) + "\n"
)

pd.DataFrame({
    "cell_name": barcodes,
    "cell_type": ["Unknown"] * len(barcodes)
}).to_csv(OUT / "Cells.csv", index=False)

# Save ground truth separately; never feed it into training.
# Frozen pre-registered labels written by crc_panel_labels.py; read only here.
ann = pd.read_csv(BASE / "pathologist_annotations.tsv", sep="\t")

assert len(ann) == len(barcodes)
assert set(ann["Barcode"]) == set(barcodes)

print("Sample:", SAMPLE)
print("Counts:", mat.shape)
print("Nonzero entries:", mat.nnz)
print("Unique genes:", len(genes))
print("Spots:", len(barcodes))
print("\nEvaluation labels:")
print(ann["evaluation_label"].value_counts())
print("\nINPUT PREPARATION COMPLETE")
