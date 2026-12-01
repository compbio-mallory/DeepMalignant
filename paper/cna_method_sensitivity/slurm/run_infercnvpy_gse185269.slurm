#!/bin/bash
#SBATCH --job-name=GBM_inferCNVpy
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_cna_methods/infercnvpy_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_cna_methods/infercnvpy_%j.err

set -euo pipefail

REV=/gpfs/research/fangroup/pb25e/malignant/gr_revision1
PYBIN=/gpfs/home/pb25e/.conda/envs/infercnvpy_env/bin/python

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=8

echo "Job: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start: $(date)"

"$PYBIN" -u \
  "$REV/scripts/sensitivity_cna_methods/run_infercnvpy_gse185269.py"

echo "Finished: $(date)"
