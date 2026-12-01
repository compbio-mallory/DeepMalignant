#!/bin/bash
#SBATCH --job-name=GBM_scMF
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/benchmarks/scmf_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/benchmarks/scmf_%j.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
BASE="$ROOT/gr_revision1/results/gse185269"
PYBIN=/gpfs/home/pb25e/.conda/envs/scmalignant/bin/python

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

cd "$ROOT"

echo "Host: $(hostname)"
echo "Start: $(date)"
echo "Python: $PYBIN"

"$PYBIN" -u scmalignantFinder/run_scmf_cli.py \
  --h5ad "$BASE/benchmarks/scmalignantfinder/GSE185269_raw.h5ad" \
  --resources_dir "$ROOT/scmalignantFinder/resources" \
  --feature_path "$ROOT/scmalignantFinder/resources/combined_tumor_up_down_degs.txt" \
  --out_h5ad "$BASE/benchmarks/scmalignantfinder/GSE185269_scMF_predicted.h5ad" \
  --method LogisticRegression \
  --norm \
  --threads 4

echo "Finished: $(date)"
