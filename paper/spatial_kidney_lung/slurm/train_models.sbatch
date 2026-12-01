#!/bin/bash
#SBATCH --job-name=crc_dm
#SBATCH --partition=genacc_q
#SBATCH --array=0-1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/visium_r3q6/crc_annotated/train_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/visium_r3q6/crc_annotated/train_%A_%a.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
PUB="$REV/external/DeepMalignant_github"

SAMPLE="${SAMPLE:?set SAMPLE}"
BASE="$REV/results/visium_r3q6/$SAMPLE"

PY=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    MODE=weighted
    GRAPH="$BASE/graphs/${SAMPLE}_CNAedge_k20_p4.npz"
    OUTDIR="$BASE/deepmalignant"
else
    MODE=constant
    GRAPH="$BASE/graphs/${SAMPLE}_constant_edge_k20.npz"
    OUTDIR="$BASE/deepmalignant_constant"
fi

mkdir -p "$OUTDIR"

OUT="$OUTDIR/run_public"

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=8
export TF_NUM_INTEROP_THREADS=2
export CUDA_VISIBLE_DEVICES=""

test -s "$GRAPH"
test -s "$BASE/graph_inputs/CNA.csv"

echo "Dataset: $SAMPLE"
echo "Mode: $MODE"
echo "Node: $(hostname)"

cd "$PUB"

"$PY" -u train.py \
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
  --resolution 1.0 \
  --lambda_contrast 0.25 \
  --n_neg 256 \
  --temperature 0.1 \
  --zscore_features \
  --out_prefix "$OUT"

test -s "${OUT}.labels.tsv"
test -s "${OUT}.latent.tsv"
test -s "${OUT}.cells.txt"

echo "===== CNA-GMM MALIGNANT CALLING ====="

"$PY" -u find_tumor_clusters.py \
  --cna_csv "$BASE/graph_inputs/CNA.csv" \
  --names_txt "${OUT}.cells.txt" \
  --labels_tsv "${OUT}.labels.tsv" \
  --latent_tsv "${OUT}.latent.tsv" \
  --out_prefix "${OUT}_gmm" \
  --center_mode per_segment_median \
  --cna_burden_mode mean_abs \
  --cluster_stat median \
  --tumor_posterior_thr 0.5 \
  --seed 42

echo "===== MALIGNANT CLUSTERS ====="
cat "${OUT}_gmm.tumor_clusters.txt"

echo "COMPLETED: $MODE"
date
