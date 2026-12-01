#!/bin/bash
#SBATCH --job-name=precancell_manifest
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=genacc_q

set -eo pipefail

if [ -z "${MANIFEST:-}" ]; then
  echo "ERROR: MANIFEST environment variable not set"
  exit 1
fi

if [ ! -f "$MANIFEST" ]; then
  echo "ERROR: manifest not found: $MANIFEST"
  exit 1
fi

source ~/.bashrc 2>/dev/null || true
conda activate precancell_r
export R_LIBS_USER=~/R/x86_64-pc-linux-gnu-library/4.2

LINE_NO=$((SLURM_ARRAY_TASK_ID + 2))
LINE=$(sed -n "${LINE_NO}p" "$MANIFEST")

if [ -z "$LINE" ]; then
  echo "ERROR: no line ${LINE_NO} in $MANIFEST"
  exit 1
fi

IFS=$'\t' read -r DATASET SAMPLE MTX GENES CELLS_ORDER CELLS_CSV OUT_TSV <<< "$LINE"

echo "==== START ===="
date
hostname
echo "MANIFEST=$MANIFEST"
echo "TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "DATASET=$DATASET"
echo "SAMPLE=$SAMPLE"
echo "MTX=$MTX"
echo "GENES=$GENES"
echo "CELLS_ORDER=$CELLS_ORDER"
echo "CELLS_CSV=$CELLS_CSV"
echo "OUT_TSV=$OUT_TSV"
echo "R=$(which R)"

ls -l "$MTX" "$GENES" "$CELLS_ORDER" "$CELLS_CSV"

Rscript /gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/scripts/run_precancell_one.R \
  "$DATASET" "$SAMPLE" "$MTX" "$GENES" "$CELLS_ORDER" "$SLURM_CPUS_PER_TASK" "$OUT_TSV"

echo "==== END ===="
date
