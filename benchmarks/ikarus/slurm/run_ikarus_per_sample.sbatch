#!/bin/bash
#SBATCH --job-name=ikarus_ps_3ds
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=1-22

set -euo pipefail

BENCH="/gpfs/research/fangroup/pb25e/malignant/benchmark/ikarus_per_sample"
cd "$BENCH"

echo "[INFO] host=$(hostname)"
echo "[INFO] pwd=$(pwd)"
date

./scripts/run_one_sample.sh "${SLURM_ARRAY_TASK_ID}"

date
