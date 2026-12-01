#!/usr/bin/env python3

import sys
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmwrite

sample = sys.argv[1]

assert sample.startswith("crc_sn"), sample

root = Path("/gpfs/research/fangroup/pb25e/malignant")
base = root / "gr_revision1/results/visium_r3q6" / sample
indir = base / "deepmalignant_input"
outdir = base / "graph_inputs"

outdir.mkdir(parents=True, exist_ok=True)

rna = sp.load_npz(
    indir / "rna_counts_spots_x_genes.npz"
).tocsr()

genes = (indir / "rna_genes.txt").read_text().splitlines()
barcodes = (indir / "rna_barcodes.txt").read_text().splitlines()

assert rna.shape == (len(barcodes), len(genes))
assert len(set(barcodes)) == len(barcodes)
assert len(set(genes)) == len(genes)
assert np.isfinite(rna.data).all()
assert (rna.data >= 0).all()

cells = pd.DataFrame({
    "cell_name": barcodes,
    "cell_type": ["Unknown"] * len(barcodes)
})

cells.to_csv(outdir / "Cells.csv", index=False)

(outdir / "Genes.txt").write_text(
    "\n".join(genes) + "\n"
)

# Public graph builder detects the MTX orientation.
# Write genes x spots, matching the original convention.
with gzip.open(outdir / "GeneExpression.mtx.gz", "wb") as f:
    mmwrite(f, rna.T.tocoo())

print("Sample:", sample)
print("RNA spots x genes:", rna.shape)
print("Cells.csv:", len(cells))
print("Unique barcodes:", len(set(barcodes)))
print("Prepared graph inputs:", outdir)
