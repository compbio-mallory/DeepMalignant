#!/bin/bash
#SBATCH --job-name=GBM_CopyKAT
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/copykat_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/copykat_%j.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
ENV=/gpfs/home/pb25e/.conda/envs/copykat_1.2.5

cd "$ROOT"

echo "Hostname: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Start: $(date)"
echo "R executable: $ENV/bin/Rscript"

"$ENV/bin/Rscript" --vanilla \
  "$ROOT/gr_revision1/scripts/gse185269/run_copykat.R"

echo "End: $(date)"
