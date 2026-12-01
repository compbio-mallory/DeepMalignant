#!/bin/bash
#SBATCH --job-name=GBM_PreCan
#SBATCH --partition=genacc_q
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/benchmarks/precancell_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/benchmarks/precancell_%j.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
BASE="$ROOT/gr_revision1/results/gse185269"
RSCRIPT=/gpfs/home/pb25e/.conda/envs/precancell_r/bin/Rscript

# PreCanCell is in the historical personal R library.
# The wrapper prioritizes conda's compatible irlba package.
export R_LIBS_USER="$HOME/R/x86_64-pc-linux-gnu-library/4.2"

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "$ROOT"

echo "=== GSE185269 PRECANCELL ==="
echo "Host: $(hostname)"
echo "Start: $(date)"
echo "R: $($RSCRIPT --version 2>&1)"

"$RSCRIPT" --vanilla \
  gr_revision1/scripts/gse185269/benchmarks/run_precancell_entry.R \
  GSE185269 \
  GBM \
  "$BASE/inputs/GSE185269_RNA.mtx" \
  "$BASE/inputs/GSE185269_Genes.txt" \
  "$BASE/benchmarks/precancell/GSE185269_cells_order.txt" \
  8 \
  "$BASE/benchmarks/precancell/GSE185269_precancell.tsv"

echo "=== PRECANCELL FINISHED ==="
echo "End: $(date)"
