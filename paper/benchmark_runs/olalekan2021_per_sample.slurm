#!/bin/bash
#SBATCH --job-name=olalekan2021_ps
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=1-6

set -euo pipefail

# ---------- env ----------
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

COMPARE_TAG=autocall2_locked_v1
AUTO_TAG=autocall2_centerNone_v1

DATA_DIR=datasets/olalekan_2021
SPLITS=${DATA_DIR}/splits_olalekan2021

GENES_TXT=${DATA_DIR}/Data_Olalekan2021_Ovarian/Genes.txt
SIG_GENES=signatures/master_signature_genes_unique.txt

# pick SID by array index
SID=$(sed -n "${SLURM_ARRAY_TASK_ID}p" ${SPLITS}/logs/samples.txt)

CELLS_CSV_SAMPLE=${SPLITS}/cells_csv/Cells.sample_${SID}.csv
CNA_SAMPLE=${SPLITS}/cna/CNA.sample_${SID}.csv
MTX_SAMPLE=${SPLITS}/rna/Exp.sample_${SID}.mtx

OUTDIR=results/${COMPARE_TAG}/olalekan2021/per_sample/${SID}
mkdir -p "${OUTDIR}" logs results/${COMPARE_TAG}/olalekan2021/inputs

INPUT_NPZ=results/${COMPARE_TAG}/olalekan2021/inputs/${SID}.npz
OUT_PREFIX=${OUTDIR}/run

echo "=== Olalekan2021 per-sample run ==="
echo "COMPARE_TAG=${COMPARE_TAG}"
echo "AUTO_TAG=${AUTO_TAG}"
echo "SID=${SID}"
echo "HOST=$(hostname)"
echo "START=$(date)"
echo "CELLS_CSV_SAMPLE=${CELLS_CSV_SAMPLE}"
echo "CNA_SAMPLE=${CNA_SAMPLE}"
echo "MTX_SAMPLE=${MTX_SAMPLE}"
echo "INPUT_NPZ=${INPUT_NPZ}"
echo "OUT_PREFIX=${OUT_PREFIX}"
echo "================================="

# ---------- Step 1: Build Graph Inputs ----------
$PYBIN build_graph_inputs_v4_cnaedge_rawcos.py \
  --cna_csv "${CNA_SAMPLE}" \
  --cells_csv "${CELLS_CSV_SAMPLE}" \
  --genes_txt "${GENES_TXT}" \
  --mtx "${MTX_SAMPLE}" \
  --sig_genes_txt "${SIG_GENES}" \
  --k 20 \
  --power 4.0 \
  --out "${INPUT_NPZ}"

# ---------- Step 2: Train ----------
$PYBIN train_rna.py \
  --npz "${INPUT_NPZ}" \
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
  --out_prefix "${OUT_PREFIX}"

# ---------- Step 3: Unsupervised tumor calling ----------
$PYBIN auto_call_tumor_clusters_unsup_v2.py \
  --cna_csv "${CNA_SAMPLE}" \
  --names_txt "${OUT_PREFIX}.cells.txt" \
  --labels_tsv "${OUT_PREFIX}.labels.tsv" \
  --latent_tsv "${OUT_PREFIX}.latent.tsv" \
  --out_prefix "${OUT_PREFIX}" \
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
  --tag "${AUTO_TAG}"

# ---------- Step 4: Eval (use the intersected Cells.sample CSV!) ----------
$PYBIN eval_unsup_tumor_clusters.py \
  --cells_csv "${CELLS_CSV_SAMPLE}" \
  --names_txt "${OUT_PREFIX}.cells.txt" \
  --labels_tsv "${OUT_PREFIX}.${AUTO_TAG}.labels.tsv" \
  --tumor_clusters_txt "${OUT_PREFIX}.${AUTO_TAG}.tumor_clusters.txt" \
  --out_prefix "${OUT_PREFIX}.${AUTO_TAG}"

echo "=== DONE $(date) ==="