#!/bin/bash
#SBATCH --job-name=moncada2020
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=genacc_q
#SBATCH --array=0-1

set -euo pipefail

# ---- env ----
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

# ---- tags ----
COMPARE_TAG=autocall2_locked_v1
AUTO_TAG=autocall2_centerNone_v1

# ---- dataset paths ----
DATA_DIR=datasets/moncada_et_al_2020
CELLS_ALL=${DATA_DIR}/Data_Moncada2020_Pancreas/Cells.csv
GENES=${DATA_DIR}/Data_Moncada2020_Pancreas/Genes.txt
SIG=signatures/master_signature_genes_unique.txt

SPLITS=${DATA_DIR}/splits_moncada2020
SAMPLES_TXT=${SPLITS}/logs/samples.txt

# ---- choose sample by array id ----
SID=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$SAMPLES_TXT")

CELLS_SAMPLE=${SPLITS}/cells_csv/Cells.sample_${SID}.csv
CNA_SAMPLE=${SPLITS}/cna/CNA.sample_${SID}.csv
MTX_SAMPLE=${SPLITS}/rna/Exp.sample_${SID}.mtx

# ---- output layout (short) ----
OUTDIR=results/${COMPARE_TAG}/moncada2020/per_sample/${SID}
mkdir -p logs "$OUTDIR" results/${COMPARE_TAG}/moncada2020/inputs

OUT_PREFIX=${OUTDIR}/run
INPUT_NPZ=results/${COMPARE_TAG}/moncada2020/inputs/${SID}.npz

echo "=== Moncada2020 per-sample run ==="
echo "COMPARE_TAG=${COMPARE_TAG}"
echo "AUTO_TAG=${AUTO_TAG}"
echo "SID=${SID}"
echo "HOST=$(hostname).local"
echo "START=$(date)"
echo "CELLS_CSV_SAMPLE=${CELLS_SAMPLE}"
echo "CNA_SAMPLE=${CNA_SAMPLE}"
echo "MTX_SAMPLE=${MTX_SAMPLE}"
echo "INPUT_NPZ=${INPUT_NPZ}"
echo "OUT_PREFIX=${OUT_PREFIX}"
echo "================================="
# intersection list created earlier during split step
FIXED_LIST=${SPLITS}/cell_lists/sample_${SID}.cells.cna_intersection.txt

# build an intersected Cells.csv so MTX cols == Cells.csv rows
CELLS_SAMPLE_INT=${OUTDIR}/Cells.sample_${SID}.cna_intersection.csv
awk -F, -v list="${FIXED_LIST}" '
  BEGIN{
    while((getline x < list)>0){ want[x]=1 }
    close(list)
  }
  NR==1{ print; next }
  ($1 in want){ print }
' "${CELLS_SAMPLE}" > "${CELLS_SAMPLE_INT}"

echo "[INFO] Cells.sample rows total=$(($(wc -l < "${CELLS_SAMPLE}")-1)) intersected=$(($(wc -l < "${CELLS_SAMPLE_INT}")-1))"
echo "[INFO] FIXED_LIST lines=$(wc -l < "${FIXED_LIST}")"

# ---- Step 1: Build graph inputs ----
$PYBIN build_graph_inputs_v4_cnaedge_rawcos.py \
  --cna_csv "${CNA_SAMPLE}" \
  --cells_csv "${CELLS_SAMPLE_INT}" \
  --genes_txt "${GENES}" \
  --mtx "${MTX_SAMPLE}" \
  --sig_genes_txt "${SIG}" \
  --k 20 \
  --power 4.0 \
  --out "${INPUT_NPZ}" \
  --allow_missing_cna
  
# ---- Step 2: Train ----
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

# ---- Step 3: Unsupervised tumor calling ----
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

# ---- Step 4: Evaluation (only here use GT from per-sample Cells.csv) ----
$PYBIN eval_unsup_tumor_clusters.py \
  --cells_csv "${CELLS_SAMPLE}" \
  --names_txt "${OUT_PREFIX}.cells.txt" \
  --labels_tsv "${OUT_PREFIX}.${AUTO_TAG}.labels.tsv" \
  --tumor_clusters_txt "${OUT_PREFIX}.${AUTO_TAG}.tumor_clusters.txt" \
  --out_prefix "${OUT_PREFIX}.${AUTO_TAG}"

echo "=== DONE $(date) ==="
