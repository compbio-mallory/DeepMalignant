#!/bin/bash
#SBATCH --job-name=lee2020_ps
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=genacc_q
#SBATCH --array=0-13

set -euo pipefail

# --- python env ---
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

# --- tags ---
COMPARE_TAG=autocall2_locked_v1
AUTO_TAG=autocall2_centerNone_v1

# --- dataset paths ---
DATA_DIR=datasets/lee_et_al_2020
LEE_SPLITS=${DATA_DIR}/splits_lee2020
GENES_TXT=${DATA_DIR}/Data_Lee2020_Colorectal/Genes.txt
SIG_GENES=signatures/master_signature_genes_unique.txt

# 14 samples only (SMC25 excluded)
SIDS=(SMC01 SMC02 SMC04 SMC07 SMC08 SMC09 SMC11 SMC14 SMC15 SMC16 SMC18 SMC20 SMC21 SMC23)
SID=${SIDS[$SLURM_ARRAY_TASK_ID]}

# inputs (per sample)
CELLS_CSV_SAMPLE=${LEE_SPLITS}/cells_csv/Cells.sample_${SID}.csv
CNA_SAMPLE=${LEE_SPLITS}/cna/CNA.sample_${SID}.csv
MTX_SAMPLE=${LEE_SPLITS}/rna/Exp.sample_${SID}.mtx

# outputs (short + obvious)
RUN_DIR=results/${COMPARE_TAG}/lee2020/per_sample/${SID}
mkdir -p "${RUN_DIR}" logs
PFX=${RUN_DIR}/run

echo "=== Lee2020 per-sample run ==="
echo "COMPARE_TAG=${COMPARE_TAG}"
echo "AUTO_TAG=${AUTO_TAG}"
echo "SID=${SID}"
echo "HOST=$(hostname)"
echo "START=$(date)"
echo "CELLS_CSV_SAMPLE=${CELLS_CSV_SAMPLE}"
echo "CNA_SAMPLE=${CNA_SAMPLE}"
echo "MTX_SAMPLE=${MTX_SAMPLE}"
echo "OUT_PREFIX=${PFX}"
echo "================================"

# sanity checks
if [[ ! -s "${CELLS_CSV_SAMPLE}" ]]; then
  echo "[FATAL] missing CELLS_CSV_SAMPLE=${CELLS_CSV_SAMPLE}" >&2
  exit 2
fi
if [[ ! -s "${CNA_SAMPLE}" ]]; then
  echo "[FATAL] missing CNA_SAMPLE=${CNA_SAMPLE}" >&2
  exit 2
fi
if [[ ! -s "${MTX_SAMPLE}" ]]; then
  echo "[FATAL] missing MTX_SAMPLE=${MTX_SAMPLE}" >&2
  exit 2
fi
if [[ ! -s "${GENES_TXT}" ]]; then
  echo "[FATAL] missing GENES_TXT=${GENES_TXT}" >&2
  exit 2
fi
if [[ ! -s "${SIG_GENES}" ]]; then
  echo "[FATAL] missing SIG_GENES=${SIG_GENES}" >&2
  exit 2
fi

# -------------------------
# Step 1: Build inputs
# -------------------------
${PYBIN} build_graph_inputs_v4_cnaedge_rawcos.py \
  --cna_csv "${CNA_SAMPLE}" \
  --cells_csv "${CELLS_CSV_SAMPLE}" \
  --genes_txt "${GENES_TXT}" \
  --mtx "${MTX_SAMPLE}" \
  --sig_genes_txt "${SIG_GENES}" \
  --k 20 \
  --power 4.0 \
  --allow_missing_cna \
  --out "${PFX}.npz"

# -------------------------
# Step 2: Train
# -------------------------
${PYBIN} train_rna.py \
  --npz "${PFX}.npz" \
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
  --out_prefix "${PFX}"

# -------------------------
# Step 3: Autocall (tagged, no overwrite)
# -------------------------
${PYBIN} auto_call_tumor_clusters_unsup_v2.py \
  --cna_csv "${CNA_SAMPLE}" \
  --names_txt "${PFX}.cells.txt" \
  --labels_tsv "${PFX}.labels.tsv" \
  --latent_tsv "${PFX}.latent.tsv" \
  --out_prefix "${PFX}" \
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

# -------------------------
# Step 4: Eval (sample Cells.csv)
# -------------------------
${PYBIN} eval_unsup_tumor_clusters.py \
  --cells_csv "${CELLS_CSV_SAMPLE}" \
  --names_txt "${PFX}.cells.txt" \
  --labels_tsv "${PFX}.${AUTO_TAG}.labels.tsv" \
  --tumor_clusters_txt "${PFX}.${AUTO_TAG}.tumor_clusters.txt" \
  --out_prefix "${PFX}.${AUTO_TAG}"

echo "=== DONE ${SID} at $(date) ==="