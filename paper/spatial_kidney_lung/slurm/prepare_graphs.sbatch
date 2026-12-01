#!/bin/bash
#SBATCH --job-name=crc_graphs
#SBATCH --partition=genacc_q
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/visium_r3q6/crc_annotated/graphs_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/visium_r3q6/crc_annotated/graphs_%j.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
SAMPLE="${SAMPLE:?set SAMPLE}"

SRC="$REV/scripts/visium_r3q6/tls_panel"
PUB="$REV/external/DeepMalignant_github"
BASE="$REV/results/visium_r3q6/$SAMPLE"

PY=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
R=/gpfs/home/pb25e/.conda/envs/copykat_1.2.5/bin/Rscript

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

test -s "$BASE/copykat/cna_matrix.rds"
test -s "$BASE/copykat/predictions.tsv"
test -s "$PUB/test_data/GeneSignatures.txt"

echo "===== ALIGN CNA ====="
"$R" --vanilla "$SRC/panel_prepare_cna.R" "$SAMPLE"

echo "===== ALIGN RNA ====="
"$PY" -u "$SRC/panel_align_rna.py" "$SAMPLE"

echo "===== PREPARE GRAPH INPUTS ====="
"$PY" -u "$SRC/panel_prepare_graph_files.py" "$SAMPLE"

echo "===== EXPORT CNA CSV ====="
"$R" --vanilla "$SRC/panel_export_cna.R" "$SAMPLE"

echo "===== BUILD CNA-WEIGHTED GRAPH ====="

mkdir -p "$BASE/graphs"

"$PY" -u "$PUB/build_graph_inputs.py" \
  --cna_csv "$BASE/graph_inputs/CNA.csv" \
  --cells_csv "$BASE/graph_inputs/Cells.csv" \
  --genes_txt "$BASE/graph_inputs/Genes.txt" \
  --mtx "$BASE/graph_inputs/GeneExpression.mtx.gz" \
  --sig_genes_txt "$PUB/test_data/GeneSignatures.txt" \
  --k 20 \
  --power 4.0 \
  --coalesce max \
  --seed 0 \
  --out "$BASE/graphs/${SAMPLE}_CNAedge_k20_p4.npz"

echo "===== CREATE CONSTANT-EDGE GRAPH ====="

"$PY" - "$BASE/graphs" "$SAMPLE" <<'PY'
import sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
sample = sys.argv[2]

src = folder / f"{sample}_CNAedge_k20_p4.npz"
dst = folder / f"{sample}_constant_edge_k20.npz"

with np.load(src, allow_pickle=True) as data:
    arrays = {k: data[k] for k in data.files}

assert arrays["rna_feat"].shape[0] > 0
assert arrays["edge_index"].shape[0] == 2
assert arrays["edge_weight"].shape[0] == arrays["edge_index"].shape[1]
assert len(arrays["cell_names"]) == arrays["rna_feat"].shape[0]

arrays["edge_weight"] = np.ones_like(
    arrays["edge_weight"], dtype=np.float32
)

np.savez_compressed(dst, **arrays)

with np.load(dst, allow_pickle=True) as data:
    assert np.all(data["edge_weight"] == 1.0)

print("Graph cells:", len(arrays["cell_names"]))
print("Graph edges:", arrays["edge_index"].shape[1])
print("Saved weighted:", src)
print("Saved constant:", dst)
PY

echo "CRC GRAPH PREPARATION COMPLETED"
date
