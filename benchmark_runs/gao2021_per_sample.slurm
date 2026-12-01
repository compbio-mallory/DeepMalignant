#!/bin/bash
#SBATCH --job-name=gao2021_ps
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=genacc_q
#SBATCH --array=0-3

set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
COMPARE_TAG=autocall2_locked_v1
CENTER_MODE=none          # we’ll decide after CNA stats; set to none if already centered
NEW_TAG=autocall2_centerNone_v1

DATA_DIR=datasets/gao_et_al_2021
CELLS_CSV_ALL=${DATA_DIR}/Data_Gao2021_Breast/Breast/Cells.csv
GENES_TXT=${DATA_DIR}/Data_Gao2021_Breast/Breast/Genes.txt
MTX_ALL=${DATA_DIR}/Data_Gao2021_Breast/Breast/Exp_data_UMIcounts.mtx

CNA_RAW=${DATA_DIR}/CNA_matrix_Gao2021_Breast/CNAs_Breast.csv
CNA_FILT=${DATA_DIR}/CNA_matrix_Gao2021_Breast/CNAs_Breast.var_ge_0.02.csv

SIG_GENES=signatures/master_signature_genes_unique.txt
GAO_SPLITS=${DATA_DIR}/splits_gao2021

mkdir -p logs

# --- samples list ---
SAMPLES_TXT=${GAO_SPLITS}/logs/samples.txt
if [[ ! -s "$SAMPLES_TXT" ]]; then
  echo "[FATAL] missing $SAMPLES_TXT (run the split prep first)" >&2
  exit 2
fi

# map array index -> sample id
SID=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$SAMPLES_TXT" || true)
if [[ -z "${SID}" ]]; then
  echo "[INFO] task ${SLURM_ARRAY_TASK_ID} has no SID (past end). exiting."
  exit 0
fi

CELL_LIST=${GAO_SPLITS}/cell_lists/sample_${SID}.cells.cna_intersection.txt
CELLS_CSV_SAMPLE=${GAO_SPLITS}/cells_csv/Cells.sample_${SID}.csv
CNA_SAMPLE=${GAO_SPLITS}/cna/CNA.sample_${SID}.csv

MTX_SAMPLE=${GAO_SPLITS}/rna/Exp.sample_${SID}.mtx
CELL_ORDER=${GAO_SPLITS}/rna/Exp.sample_${SID}.cells_order.txt

# short + obvious run dir/prefix
RUN_DIR=results/${COMPARE_TAG}/gao2021/per_sample/sample_${SID}
PFX=${RUN_DIR}/run

mkdir -p "${RUN_DIR}"

echo "=== Gao2021 per-sample ==="
echo "SID=${SID}"
echo "RUN_DIR=${RUN_DIR}"
echo "PFX=${PFX}"
echo "CENTER_MODE=${CENTER_MODE}"
echo "HOST=$(hostname)"
echo "START=$(date)"
echo "========================="

# --- Step 0: Filter CNA once (shared) ---
if [ ! -s "${CNA_FILT}" ]; then
  $PYBIN filter_cna_bins_var.py \
    --cna_csv "${CNA_RAW}" \
    --out_csv "${CNA_FILT}" \
    --min_var 0.02
fi

# sanity checks
for f in "$CELL_LIST" "$CELLS_CSV_SAMPLE" "$CNA_SAMPLE"; do
  if [[ ! -s "$f" ]]; then
    echo "[FATAL] missing or empty: $f" >&2
    exit 2
  fi
done

# --- Build per-sample MTX (if not already made) ---
if [[ ! -s "$MTX_SAMPLE" ]]; then
  $PYBIN subset_mtx_by_cells.py \
    --mtx "${MTX_ALL}" \
    --cells_csv_all "${CELLS_CSV_ALL}" \
    --cell_list "${CELL_LIST}" \
    --out_mtx "${MTX_SAMPLE}" \
    --out_cell_order_txt "${CELL_ORDER}"
fi

# --- Step 1: Build Graph Inputs ---
INPUT_NPZ=${RUN_DIR}/inputs.npz
$PYBIN build_graph_inputs_v4_cnaedge_rawcos.py \
  --cna_csv "${CNA_SAMPLE}" \
  --cells_csv "${CELLS_CSV_SAMPLE}" \
  --genes_txt "${GENES_TXT}" \
  --mtx "${MTX_SAMPLE}" \
  --sig_genes_txt "${SIG_GENES}" \
  --k 20 \
  --power 4.0 \
  --out "${INPUT_NPZ}"

# --- Step 2: Train Model ---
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
  --out_prefix "${PFX}"

# --- Step 3: Autocall (tagged; no overwrite) ---
$PYBIN auto_call_tumor_clusters_unsup_v2.py \
  --cna_csv "${CNA_SAMPLE}" \
  --names_txt "${PFX}.cells.txt" \
  --labels_tsv "${PFX}.labels.tsv" \
  --latent_tsv "${PFX}.latent.tsv" \
  --out_prefix "${PFX}" \
  --allow_missing_cna \
  --center_mode "${CENTER_MODE}" \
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
  --tag "${NEW_TAG}"

# --- Step 4: Eval (per-sample GT) ---
$PYBIN eval_unsup_tumor_clusters.py \
  --cells_csv "${CELLS_CSV_SAMPLE}" \
  --names_txt "${PFX}.cells.txt" \
  --labels_tsv "${PFX}.${NEW_TAG}.labels.tsv" \
  --tumor_clusters_txt "${PFX}.${NEW_TAG}.tumor_clusters.txt" \
  --out_prefix "${PFX}.${NEW_TAG}"

echo "=== DONE $(date) ==="