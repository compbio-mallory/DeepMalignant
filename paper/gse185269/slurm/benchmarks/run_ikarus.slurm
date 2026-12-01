#!/bin/bash
#SBATCH --job-name=GBM_Ikarus
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/benchmarks/ikarus_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/benchmarks/ikarus_%j.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
BASE="$REV/results/gse185269"
IKROOT="$ROOT/benchmark/ikarus"
PYBIN=/gpfs/home/pb25e/.conda/envs/ikarus_bench/bin/python

INPUT="$BASE/benchmarks/scmalignantfinder/GSE185269_raw.h5ad"
ASSETS="$IKROOT/results/assets"
OUT="$BASE/benchmarks/ikarus"

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

test -f "$INPUT"
test -f "$ASSETS/signatures.gmt"
test -f "$ASSETS/core_model.joblib"

cd "$IKROOT"

echo "=== GSE185269 IKARUS ==="
echo "Hostname: $(hostname)"
echo "Start: $(date)"
echo "Input: $INPUT"
echo "Output: $OUT"

"$PYBIN" -u scripts/run_ikarus_predict.py \
  --h5ad "$INPUT" \
  --outdir "$OUT" \
  --name gse185269 \
  --signatures_gmt "$ASSETS/signatures.gmt" \
  --model_path "$ASSETS/core_model.joblib"

echo "=== IKARUS FINISHED ==="
echo "End: $(date)"
