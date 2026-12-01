#!/bin/bash
#SBATCH --job-name=GBM_CNA_DM
#SBATCH --array=0-1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_cna_methods/deepmalignant_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_cna_methods/deepmalignant_%A_%a.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
PUB="$REV/external/DeepMalignant_github"
WORK="$REV/results/sensitivity_cna_methods/gse185269"

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

METHODS=(infercna infercnvpy)
METHOD="${METHODS[$SLURM_ARRAY_TASK_ID]}"

GRAPH="$WORK/graphs/GSE185269_${METHOD}_top209_k20_p4.npz"

OUTDIR="$WORK/deepmalignant/$METHOD"
OUT="$OUTDIR/run_public_top209"

EXPECTED_COMMIT=c72532aa1b9a3b4ef2566007936931389d6b4bca
ACTUAL_COMMIT=$(git -C "$PUB" rev-parse HEAD)

if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
    echo "ERROR: Public DeepMalignant commit mismatch"
    exit 1
fi

if ! git -C "$PUB" diff --quiet -- || \
   ! git -C "$PUB" diff --cached --quiet --; then
    echo "ERROR: Public DeepMalignant source modified"
    exit 1
fi

test -f "$GRAPH"
test -x "$PYBIN"

mkdir -p "$OUTDIR"

# Protect completed runs from accidental overwrite.
if compgen -G "${OUT}.*" > /dev/null; then
    echo "ERROR: Output prefix already contains files: $OUT"
    exit 1
fi

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS="$SLURM_CPUS_PER_TASK"
export TF_NUM_INTEROP_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2
export CUDA_VISIBLE_DEVICES=""

cd "$PUB"

echo "===================================="
echo "GSE185269 CNA Method Sensitivity"
echo "Method: $METHOD"
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start: $(date)"
echo "Commit: $ACTUAL_COMMIT"
echo "Graph: $GRAPH"
echo "Output: $OUT"
echo "===================================="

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

echo "===================================="
echo "Training completed: $METHOD"
echo "End: $(date)"
echo "===================================="
