#!/bin/bash
#SBATCH --job-name=crc_copykat
#SBATCH --partition=genacc_q
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/visium_r3q6/crc_annotated/copykat_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/visium_r3q6/crc_annotated/copykat_%j.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
R=/gpfs/home/pb25e/.conda/envs/copykat_1.2.5/bin/Rscript
SAMPLE="${SAMPLE:?set SAMPLE}"

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=8

test -x "$R"
test -s "$REV/scripts/visium_r3q6/run_copykat.R"

echo "CRC COPYKAT START"
date
hostname

"$R" --vanilla \
  "$REV/scripts/visium_r3q6/run_copykat.R" \
  "$SAMPLE"

echo "CRC COPYKAT COMPLETED"
date
