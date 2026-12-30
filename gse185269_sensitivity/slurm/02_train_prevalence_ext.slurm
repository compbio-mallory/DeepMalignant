#!/bin/bash
#SBATCH --job-name=GBM_prev_ext
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --partition=genacc_q
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_gse185269/prev_ext_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_gse185269/prev_ext_%A_%a.err

# Prevalence sensitivity with DeepMalignant v2 (same subsets/graphs as prevalence_v1), seed 42.
set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
EXP="$REV/results/sensitivity_gse185269/prevalence_v1"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
V2="$REV/v2_model"
: "${SLURM_ARRAY_TASK_ID:?Submit as a SLURM array}"

RID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$EXP/run_ids_ext.txt")
test -n "$RID"
GRAPH="$EXP/inputs/${RID}.npz"
OUT="$EXP/runs_v2/${RID}/deepmalignant"
test -s "$GRAPH"; mkdir -p "$(dirname "$OUT")"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK}" TF_NUM_INTEROP_THREADS=2 TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES=""

echo "=== GSE185269 prevalence v2: $RID host=$(hostname) start=$(date)"
"$PYBIN" -u "$V2/train_rna_seeded.py" --npz "$GRAPH" --hidden1 64 --hidden2 16 --epochs 1000 --lr 1e-3 \
  --clusterer leiden --latent_knn 30 --resolution 2.0 --lambda_contrast 0.25 --temperature 0.1 --n_neg 256 \
  --zscore_features --seed 42 --out_prefix "$OUT"
test -s "${OUT}.cells.txt"; test -s "${OUT}.labels.tsv"; test -s "${OUT}.latent.tsv"
echo "=== TRAINING COMPLETE $RID end=$(date)"
