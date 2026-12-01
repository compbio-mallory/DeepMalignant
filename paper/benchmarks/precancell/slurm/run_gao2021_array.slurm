#!/bin/bash
#SBATCH --job-name=precancell_gao_ps
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=0-3

set -eo pipefail

source ~/.bashrc 2>/dev/null || true
conda activate precancell_r
export R_LIBS_USER=~/R/x86_64-pc-linux-gnu-library/4.2

SAMPLES=(DCIS1 TNBC1 TNBC2 TNBC3)
SID="${SAMPLES[$SLURM_ARRAY_TASK_ID]}"

BASE="/gpfs/research/fangroup/pb25e/malignant/datasets/gao_et_al_2021/splits_gao2021"
MTX="${BASE}/rna/Exp.sample_${SID}.mtx"
CELLS="${BASE}/rna/Exp.sample_${SID}.cells_order.txt"

# Gao splits don't show per-sample Genes.* in your listing, so use the global Genes.txt from the original Breast folder:
GENES="/gpfs/research/fangroup/pb25e/malignant/datasets/gao_et_al_2021/Data_Gao2021_Breast/Breast/Genes.txt"

OUT="/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/results/gao2021/${SID}.precancell.tsv"

echo "==== START ===="
date
hostname
echo "SID=$SID"
echo "MTX=$MTX"
echo "GENES=$GENES"
echo "CELLS=$CELLS"
echo "OUT=$OUT"
echo "R=$(which R)"

Rscript /gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/scripts/run_precancell_one.R \
  gao "$SID" "$MTX" "$GENES" "$CELLS" "$SLURM_CPUS_PER_TASK" "$OUT"

echo "==== END ===="
date
