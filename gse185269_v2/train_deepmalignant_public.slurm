#!/bin/bash
#SBATCH --job-name=GBM_DeepMal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/deepmalignant_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/deepmalignant_%j.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
PUB="$REV/external/DeepMalignant_github"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

GRAPH="$REV/results/gse185269/graphs/GSE185269_RNAfeat_CNAedge_var002_k20_p4.npz"
OUT="$REV/results/gse185269/deepmalignant/run_public_var002"

EXPECTED_COMMIT=c72532aa1b9a3b4ef2566007936931389d6b4bca
ACTUAL_COMMIT=$(git -C "$PUB" rev-parse HEAD)

if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
    echo "ERROR: Public GitHub commit does not match!"
    exit 1
fi

if ! git -C "$PUB" diff --quiet -- ||    ! git -C "$PUB" diff --cached --quiet --; then
    echo "ERROR: Tracked public source files are modified."
    exit 1
fi

test -f "$GRAPH"
test -x "$PYBIN"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_NUM_INTEROP_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2
export CUDA_VISIBLE_DEVICES=""

cd "$PUB"

echo "=== GSE185269 DeepMalignant Training ==="
echo "Hostname: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Start: $(date)"
echo "Public commit: $ACTUAL_COMMIT"
echo "Python: $PYBIN"
echo "Graph: $GRAPH"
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

echo "=== TRAINING FINISHED ==="
echo "End: $(date)"
