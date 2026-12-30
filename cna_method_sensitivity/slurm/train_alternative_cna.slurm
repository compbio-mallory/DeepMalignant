#!/bin/bash
#SBATCH --job-name=GBM_CNA_v2
#SBATCH --array=0-9
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=genacc_q
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_cna_methods/v2_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_cna_methods/v2_%A_%a.err

# CNA-method sensitivity on GSE185269 with DeepMalignant v2 (same trainer/hyperparameters as the benchmark).
# 2 methods (infercna, infercnvpy) x seeds 42-46. The CopyKAT arm is the main v2 GSE185269 run.
set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
V2="$REV/v2_model"
WORK="$REV/results/sensitivity_cna_methods/gse185269"

METHODS=(infercna infercnvpy); SEEDS=(42 43 44 45 46)
METHOD=${METHODS[$((SLURM_ARRAY_TASK_ID / 5))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}

GRAPH="$WORK/graphs/GSE185269_${METHOD}_top209_k20_p4.npz"
OUT="$WORK/deepmalignant_v2/$METHOD/seed_${SEED}/run"
test -s "$GRAPH"; mkdir -p "$(dirname "$OUT")"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS="$SLURM_CPUS_PER_TASK" TF_NUM_INTEROP_THREADS=2 TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES=""

echo "=== GSE185269 CNA-method v2: $METHOD seed=$SEED host=$(hostname) start=$(date)"
"$PYBIN" -u "$V2/train_rna_seeded.py" --npz "$GRAPH" --hidden1 64 --hidden2 16 --epochs 1000 --lr 1e-3 \
  --clusterer leiden --latent_knn 30 --resolution 2.0 --lambda_contrast 0.25 --temperature 0.1 --n_neg 256 \
  --zscore_features --seed "$SEED" --out_prefix "$OUT"
test -s "${OUT}.cells.txt"; test -s "${OUT}.labels.tsv"; test -s "${OUT}.latent.tsv"
echo "=== DONE $METHOD seed=$SEED end=$(date)"
