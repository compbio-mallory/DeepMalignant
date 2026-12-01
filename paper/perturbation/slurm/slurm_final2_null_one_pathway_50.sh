#!/bin/bash
#SBATCH --job-name=final2null
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-49

set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
ROOT=/gpfs/research/fangroup/pb25e/malignant
TAG=final2class_v1

# required env vars
: "${PATHWAY_NAME:?Need PATHWAY_NAME}"
: "${GENE_COUNT:?Need GENE_COUNT}"
: "${GENES_TXT:?Need GENES_TXT}"
: "${MTX_SAMPLE:?Need MTX_SAMPLE}"
: "${CELLS_CSV_FULL:?Need CELLS_CSV_FULL}"
: "${CELL_LIST:?Need CELL_LIST}"
: "${CNA_SAMPLE:?Need CNA_SAMPLE}"
: "${NULL_ROOT:?Need NULL_ROOT}"

MASTER_SIG=${ROOT}/signatures/master_signature_genes_unique.txt

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

RUNID=$(printf "rand_%03d" "${SLURM_ARRAY_TASK_ID}")
OUTDIR=${NULL_ROOT}/${RUNID}
mkdir -p logs "${OUTDIR}"

SEED=$((5000 + SLURM_ARRAY_TASK_ID))

MODEL_CELLS_CSV=${OUTDIR}/Cells.model.csv
REDUCED_SIG=${OUTDIR}/random_reduced_sig.txt
RANDOM_META=${OUTDIR}/random_meta.json
INPUT_NPZ=${OUTDIR}/inputs.npz
OUT_PREFIX=${OUTDIR}/run

echo "=== final2 null run ==="
echo "PATHWAY_NAME=${PATHWAY_NAME}"
echo "GENE_COUNT=${GENE_COUNT}"
echo "RUNID=${RUNID}"
echo "SEED=${SEED}"
echo "OUTDIR=${OUTDIR}"
echo "START=$(date)"
echo "======================="

awk -F, -v list="${CELL_LIST}" '
  BEGIN{
    while((getline x < list)>0){ want[x]=1 }
    close(list)
  }
  NR==1{ print; next }
  ($1 in want){ print }
' "${CELLS_CSV_FULL}" > "${MODEL_CELLS_CSV}"

"${PYBIN}" "${ROOT}/make_random_reduced_sig_same_k.py" \
  --master_sig "${MASTER_SIG}" \
  --k "${GENE_COUNT}" \
  --seed "${SEED}" \
  --out_sig "${REDUCED_SIG}" \
  --out_meta "${RANDOM_META}"

"${PYBIN}" "${ROOT}/build_graph_inputs_v4_cnaedge_rawcos.py" \
  --cna_csv "${CNA_SAMPLE}" \
  --cells_csv "${MODEL_CELLS_CSV}" \
  --genes_txt "${GENES_TXT}" \
  --mtx "${MTX_SAMPLE}" \
  --sig_genes_txt "${REDUCED_SIG}" \
  --k 20 \
  --power 4.0 \
  --allow_missing_cna \
  --out "${INPUT_NPZ}"

"${PYBIN}" "${ROOT}/train_rna.py" \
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

"${PYBIN}" "${ROOT}/auto_call_tumor_clusters_unsup_v2.py" \
  --cna_csv "${CNA_SAMPLE}" \
  --names_txt "${OUTDIR}/run.cells.txt" \
  --labels_tsv "${OUTDIR}/run.labels.tsv" \
  --latent_tsv "${OUTDIR}/run.latent.tsv" \
  --out_prefix "${OUTDIR}/run" \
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
  --tag "${TAG}"

"${PYBIN}" "${ROOT}/eval_unsup_tumor_clusters.py" \
  --cells_csv "${MODEL_CELLS_CSV}" \
  --names_txt "${OUTDIR}/run.cells.txt" \
  --labels_tsv "${OUTDIR}/run.${TAG}.labels.tsv" \
  --tumor_clusters_txt "${OUTDIR}/run.${TAG}.tumor_clusters.txt" \
  --out_prefix "${OUTDIR}/run.${TAG}"

echo "=== DONE $(date) ==="