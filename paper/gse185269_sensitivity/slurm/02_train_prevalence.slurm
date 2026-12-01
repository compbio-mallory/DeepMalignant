#!/bin/bash
#SBATCH --job-name=GBM_prev
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_gse185269/prev_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_gse185269/prev_%A_%a.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
EXP="$REV/results/sensitivity_gse185269/prevalence_v1"
PUB="$REV/external/DeepMalignant_github"

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

EXPECTED_COMMIT=c72532aa1b9a3b4ef2566007936931389d6b4bca

: "${SLURM_ARRAY_TASK_ID:?Submit as a SLURM array}"

RID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" \
  "$EXP/run_ids.txt")

if [[ -z "$RID" ]]; then
    echo "ERROR: Invalid array index"
    exit 1
fi

GRAPH="$EXP/inputs/${RID}.npz"
OUT="$EXP/runs/${RID}/deepmalignant"

test -s "$GRAPH"
test -x "$PYBIN"

ACTUAL_COMMIT=$(git -C "$PUB" rev-parse HEAD)

if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
    echo "ERROR: Model commit mismatch"
    exit 1
fi

if ! git -C "$PUB" diff --quiet -- || \
   ! git -C "$PUB" diff --cached --quiet --; then
    echo "ERROR: Public model source was modified"
    exit 1
fi

mkdir -p "$(dirname "$OUT")"

if [[ -e "${OUT}.cells.txt" ]]; then
    echo "ERROR: Existing model output; refusing overwrite"
    exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_NUM_INTEROP_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2
export CUDA_VISIBLE_DEVICES=""

cd "$PUB"

echo "=== GSE185269 Prevalence Sensitivity ==="
echo "Run: $RID"
echo "Hostname: $(hostname)"
echo "Start: $(date)"
echo "Graph: $GRAPH"
echo "Model commit: $ACTUAL_COMMIT"
echo "Output: $OUT"

"$PYBIN" -u train.py \
  --npz "$GRAPH" \
  --hidden1 64 \
  --hidden2 16 \
  --dropout 0.0 \
  --epochs 1000 \
  --lr 0.001 \
  --clusterer leiden \
  --latent_knn 30 \
  --latent_metric euclidean \
  --latent_weight_mode connectivity \
  --resolution 2.0 \
  --lambda_contrast 0.25 \
  --n_neg 256 \
  --temperature 0.1 \
  --zscore_features \
  --out_prefix "$OUT"

test -s "${OUT}.cells.txt"
test -s "${OUT}.labels.tsv"
test -s "${OUT}.latent.tsv"

echo "=== TRAINING COMPLETE ==="
echo "Run: $RID"
echo "End: $(date)"
