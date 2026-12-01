#!/bin/bash
#SBATCH --job-name=precancell_qian_ps
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=0-6

set -eo pipefail

source ~/.bashrc 2>/dev/null || true
conda activate precancell_r
export R_LIBS_USER=~/R/x86_64-pc-linux-gnu-library/4.2

SAMPLES=(42 43 47 49 51 53 54)
SID="${SAMPLES[$SLURM_ARRAY_TASK_ID]}"

BASE="/gpfs/research/fangroup/pb25e/malignant/datasets/qian_et_al_2020/splits_qian2020"
RNA="${BASE}/rna"

MTX="${RNA}/Exp_data_UMIcounts.sample_${SID}.mtx"
CELLS="${RNA}/Exp.sample_${SID}.cells_order.txt"

# Use the REAL global genes file (avoid broken symlinks)
GENES="/gpfs/research/fangroup/pb25e/malignant/datasets/qian_et_al_2020/Data_Qian2020_Breast/Genes.txt"

OUT="/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/results/qian2020/sample_${SID}.precancell.tsv"

echo "==== START ===="
date
hostname
echo "SID=$SID"
echo "MTX=$MTX"
echo "GENES=$GENES"
echo "CELLS=$CELLS"
echo "OUT=$OUT"
echo "R=$(which R)"

ls -l "$MTX" "$GENES" "$CELLS"

Rscript /gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/scripts/run_precancell_one.R \
  qian "sample_${SID}" "$MTX" "$GENES" "$CELLS" "$SLURM_CPUS_PER_TASK" "$OUT"

echo "==== END ===="
date
