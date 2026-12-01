#!/bin/bash
#SBATCH --job-name=qian2020_ps_autocall2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=genacc_q
#SBATCH --array=0-6

set -euo pipefail

# ---------- CONFIG ----------
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

COMPARE_TAG=autocall2_locked_v1

DATA_DIR=datasets/qian_et_al_2020
SPLITS=${DATA_DIR}/splits_qian2020

# Full dataset paths (used only for subsetting MTX / filtering CNA)
CELLS_ALL=${DATA_DIR}/Data_Qian2020_Breast/Cells.csv
GENES_TXT=${DATA_DIR}/Data_Qian2020_Breast/Genes.txt
MTX_ALL=${DATA_DIR}/Data_Qian2020_Breast/Exp_data_UMIcounts.mtx

CNA_RAW=${DATA_DIR}/CNA_matrix/CNA_matrix_Qian2020_Breast.csv
CNA_FILT=${DATA_DIR}/CNA_matrix/CNA_matrix_Qian2020_Breast.var_ge_0.02.csv

SIG_GENES=signatures/master_signature_genes_unique.txt

# sample id list
SIDS=(42 43 47 49 51 53 54)
SID=${SIDS[$SLURM_ARRAY_TASK_ID]}

# per-sample inputs that YOU already created
CELL_LIST=${SPLITS}/cell_lists/sample_${SID}.cells.cna_intersection.txt
CNA_SAMPLE=${SPLITS}/cna/CNA.sample_${SID}.csv
CELLS_CSV_SAMPLE=${SPLITS}/cells_csv/Cells.sample_${SID}.csv

# per-sample MTX outputs
MTX_SAMPLE=${SPLITS}/rna/Exp.sample_${SID}.mtx
CELL_ORDER_TXT=${SPLITS}/rna/Exp.sample_${SID}.cells_order.txt

# outputs
RUN_TAG=qian2020_RNAfeat_CNAedge_leiden_${COMPARE_TAG}_sample_${SID}

INPUT_NPZ=results/${COMPARE_TAG}/qian2020/inputs/${RUN_TAG}.npz
OUT_DIR=results/${COMPARE_TAG}/qian2020/runs/${RUN_TAG}
PFX=${OUT_DIR}/${RUN_TAG}

mkdir -p logs
mkdir -p ${SPLITS}/rna
mkdir -p results/${COMPARE_TAG}/qian2020/inputs
mkdir -p "${OUT_DIR}"

echo "=== Qian2020 per-sample run ==="
echo "COMPARE_TAG=${COMPARE_TAG}"
echo "ARRAY_ID=${SLURM_ARRAY_TASK_ID}"
echo "SID=${SID}"
echo "HOST=$(hostname -f)"
echo "START=$(date)"
echo "CELL_LIST=${CELL_LIST}"
echo "CNA_SAMPLE=${CNA_SAMPLE}"
echo "CELLS_CSV_SAMPLE=${CELLS_CSV_SAMPLE}"
echo "MTX_SAMPLE=${MTX_SAMPLE}"
echo "================================"

# ---------- HARD CHECKS ----------
[[ -s "${GENES_TXT}" ]] || { echo "FATAL missing GENES_TXT=${GENES_TXT}"; exit 2; }
[[ -s "${SIG_GENES}" ]] || { echo "FATAL missing SIG_GENES=${SIG_GENES}"; exit 2; }
[[ -s "${CELL_LIST}" ]] || { echo "FATAL missing CELL_LIST=${CELL_LIST}"; exit 2; }
[[ -s "${CNA_SAMPLE}" ]] || { echo "FATAL missing CNA_SAMPLE=${CNA_SAMPLE}"; exit 2; }
[[ -s "${CELLS_CSV_SAMPLE}" ]] || { echo "FATAL missing CELLS_CSV_SAMPLE=${CELLS_CSV_SAMPLE}"; exit 2; }
[[ -s "${MTX_ALL}" ]] || { echo "FATAL missing MTX_ALL=${MTX_ALL}"; exit 2; }
[[ -s "${CELLS_ALL}" ]] || { echo "FATAL missing CELLS_ALL=${CELLS_ALL}"; exit 2; }
[[ -s "${CNA_RAW}" ]] || { echo "FATAL missing CNA_RAW=${CNA_RAW}"; exit 2; }

# ---------- STEP 0: build filtered CNA (once) ----------
# Make array-safe with a lock.
LOCKDIR="logs/.lock_qian2020_cna_filt"
if [[ ! -s "${CNA_FILT}" ]]; then
  if mkdir "${LOCKDIR}" 2>/dev/null; then
    echo "Building CNA_FILT once (lock acquired)..."
    ${PYBIN} filter_cna_bins_var.py \
      --cna_csv "${CNA_RAW}" \
      --out_csv "${CNA_FILT}" \
      --min_var 0.02
    rmdir "${LOCKDIR}" || true
  else
    echo "Waiting for CNA_FILT to be created by another array task..."
    # wait up to 30 min
    for i in $(seq 1 180); do
      [[ -s "${CNA_FILT}" ]] && break
      sleep 10
    done
    [[ -s "${CNA_FILT}" ]] || { echo "FATAL CNA_FILT still missing after wait: ${CNA_FILT}"; exit 2; }
  fi
else
  echo "CNA_FILT already exists: ${CNA_FILT}"
fi

# ---------- STEP A: make per-sample MTX if missing ----------
if [[ ! -s "${MTX_SAMPLE}" ]] || [[ ! -s "${CELL_ORDER_TXT}" ]]; then
  echo "Subsetting MTX for sample ${SID}..."
  rm -f "${MTX_SAMPLE}" "${CELL_ORDER_TXT}"
  ${PYBIN} subset_mtx_by_cells.py \
    --mtx "${MTX_ALL}" \
    --cells_csv_all "${CELLS_ALL}" \
    --cell_list "${CELL_LIST}" \
    --out_mtx "${MTX_SAMPLE}" \
    --out_cell_order_txt "${CELL_ORDER_TXT}"
fi

# verify MTX_SAMPLE shape matches per-sample cells
echo "Verifying MTX_SAMPLE dimensions..."
${PYBIN} - <<PY
from scipy.io import mmread
import scipy.sparse as sp
import pandas as pd

mtx_path="${MTX_SAMPLE}"
cells_csv="${CELLS_CSV_SAMPLE}"

X = mmread(mtx_path)
if not sp.issparse(X):
    # should still have shape attr
    pass

n_cells = pd.read_csv(cells_csv).shape[0]
print("MTX_SAMPLE shape:", X.shape, "| Cells.sample rows:", n_cells)

if X.shape[1] != n_cells:
    raise SystemExit(f"FATAL: MTX_SAMPLE columns {X.shape[1]} != Cells.sample rows {n_cells}")
if X.shape[1] == 16537:
    raise SystemExit("FATAL: MTX_SAMPLE is still full dataset (16537 cols)")
PY

# ---------- STEP 1: build inputs (IMPORTANT: uses per-sample CNA + per-sample Cells + per-sample MTX) ----------
echo "Building graph inputs..."
${PYBIN} build_graph_inputs_v4_cnaedge_rawcos.py \
  --cna_csv "${CNA_SAMPLE}" \
  --cells_csv "${CELLS_CSV_SAMPLE}" \
  --genes_txt "${GENES_TXT}" \
  --mtx "${MTX_SAMPLE}" \
  --sig_genes_txt "${SIG_GENES}" \
  --k 20 \
  --power 4.0 \
  --allow_missing_cna \
  --out "${INPUT_NPZ}"

# ---------- STEP 2: train ----------
echo "Training..."
${PYBIN} train_rna.py \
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
  --out_prefix "${PFX}"

# ---------- STEP 3: UNSUPERVISED tumor calling ----------
echo "Auto-calling tumor clusters..."
${PYBIN} auto_call_tumor_clusters_unsup_v2.py \
  --cna_csv "${CNA_SAMPLE}" \
  --names_txt "${PFX}.cells.txt" \
  --labels_tsv "${PFX}.labels.tsv" \
  --latent_tsv "${PFX}.latent.tsv" \
  --out_prefix "${PFX}" \
  --allow_missing_cna \
  --center_mode per_segment_median \
  --cna_burden_mode mean_abs \
  --cluster_stat median \
  --log1p_cna \
  --tumor_posterior_thr 0.5 \
  --auto_refine \
  --also_refine_big_normals \
  --topk_big_normals 1 \
  --min_cluster_size_refine 800 \
  --max_refine_clusters 3 \
  --ambig_delta 0.12 \
  --k_auto --k_min 2 --k_max 10

# ---------- STEP 4: Evaluation ----------
echo "Evaluating..."
${PYBIN} eval_unsup_tumor_clusters.py \
  --cells_csv "${CELLS_CSV_SAMPLE}" \
  --names_txt "${PFX}.cells.txt" \
  --labels_tsv "${PFX}.autocall2.labels.tsv" \
  --tumor_clusters_txt "${PFX}.autocall2.tumor_clusters.txt" \
  --out_prefix "${PFX}.autocall2"

echo "=== DONE SID=${SID} at $(date) ==="