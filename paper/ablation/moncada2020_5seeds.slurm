#!/bin/bash
#SBATCH --job-name=moncada_5seeds
#SBATCH --output=gr_revision1/logs/%x_%A_%a.out
#SBATCH --error=gr_revision1/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=genacc_q
#SBATCH --array=0-7%4

set -euo pipefail
export PYTHONPATH=/gpfs/research/fangroup/pb25e/malignant:${PYTHONPATH:-}

cd /gpfs/research/fangroup/pb25e/malignant

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=8
export TF_NUM_INTEROP_THREADS=1

AUTO_TAG=autocall2_centerNone_v1

# 2 samples × 4 new seeds
SAMPLES=(PDAC_A PDAC_B)
SEEDS=(43 44 45 46)

SID=${SAMPLES[$((SLURM_ARRAY_TASK_ID % 2))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 2))]}

DATA_DIR=datasets/moncada_et_al_2020
SPLITS=${DATA_DIR}/splits_moncada2020

CELLS_SAMPLE=${SPLITS}/cells_csv/Cells.sample_${SID}.csv
CNA_SAMPLE=${SPLITS}/cna/CNA.sample_${SID}.csv

# Reuse original graph inputs
INPUT_NPZ=results/autocall2_locked_v1/moncada2020/inputs/${SID}.npz

# Separate revision outputs
OUTDIR=gr_revision1/results/moncada2020_5seeds/${SID}/seed_${SEED}
mkdir -p "$OUTDIR"

OUT_PREFIX=${OUTDIR}/run

echo "=== DeepMalignant five-seed validation ==="
echo "Sample: $SID"
echo "Seed: $SEED"
echo "Host: $(hostname)"
echo "Start: $(date)"
echo "Input: $INPUT_NPZ"
echo "Output: $OUTDIR"

test -s "$INPUT_NPZ"
test -s "$CELLS_SAMPLE"
test -s "$CNA_SAMPLE"

# Step 1: Training
$PYBIN gr_revision1/train_rna_seeded.py \
  --npz "$INPUT_NPZ" \
  --hidden1 64 \
  --hidden2 16 \
  --epochs 1000 \
  --lr 1e-3 \
  --clusterer leiden \
  --latent_knn 30 \
  --resolution 2.0 \
  --lambda_contrast 0.25 \
  --temperature 0.1 \
  --n_neg 256 \
  --zscore_features \
  --seed "$SEED" \
  --out_prefix "$OUT_PREFIX"

# Step 2: Unsupervised tumor calling
$PYBIN auto_call_tumor_clusters_unsup_v2.py \
  --cna_csv "$CNA_SAMPLE" \
  --names_txt "${OUT_PREFIX}.cells.txt" \
  --labels_tsv "${OUT_PREFIX}.labels.tsv" \
  --latent_tsv "${OUT_PREFIX}.latent.tsv" \
  --out_prefix "$OUT_PREFIX" \
  --allow_missing_cna \
  --center_mode none \
  --cna_burden_mode mean_abs \
  --cluster_stat median \
  --log1p_cna \
  --tumor_posterior_thr 0.5 \
  --auto_refine \
  --also_refine_big_normals \
  --topk_big_normals 1 \
  --min_cluster_size_refine 500 \
  --max_refine_clusters 3 \
  --ambig_delta 0.12 \
  --k_auto --k_min 2 --k_max 10 \
  --seed "$SEED" \
  --tag "$AUTO_TAG"

# Step 3: Evaluation
$PYBIN eval_unsup_tumor_clusters.py \
  --cells_csv "$CELLS_SAMPLE" \
  --names_txt "${OUT_PREFIX}.cells.txt" \
  --labels_tsv "${OUT_PREFIX}.${AUTO_TAG}.labels.tsv" \
  --tumor_clusters_txt "${OUT_PREFIX}.${AUTO_TAG}.tumor_clusters.txt" \
  --out_prefix "${OUT_PREFIX}.${AUTO_TAG}"

echo "=== COMPLETED: $SID seed=$SEED ==="
echo "End: $(date)"
