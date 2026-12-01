#!/bin/bash
#SBATCH --job-name=GBM_infercna
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_cna_methods/infercna_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_cna_methods/infercna_%j.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant/gr_revision1
R_ENV=/gpfs/home/pb25e/.conda/envs/infercna_r

export PATH="$R_ENV/bin:$PATH"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== GSE185269 infercna ==="
echo "Job: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Started: $(date)"

"$R_ENV/bin/Rscript" --vanilla \
  "$ROOT/scripts/sensitivity_cna_methods/run_infercna_gse185269.R"

echo "Finished: $(date)"
