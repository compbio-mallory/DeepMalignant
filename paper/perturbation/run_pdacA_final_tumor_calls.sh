#!/bin/bash
set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
ROOT=/gpfs/research/fangroup/pb25e/malignant

if [[ -z "${PATHWAY_NAME:-}" ]]; then
  echo "[FATAL] PATHWAY_NAME env var not set" >&2
  exit 2
fi

CNA_SAMPLE=${ROOT}/datasets/moncada_et_al_2020/splits_moncada2020/cna/CNA.sample_PDAC_A.csv
TAG=final2class_v1

OBS_DIR=${ROOT}/results/pathway_perturbation/moncada2020/PDAC_A/${PATHWAY_NAME}
NULL_ROOT=${ROOT}/results/pathway_null_pdacA/${PATHWAY_NAME}

echo "=== PDAC_A final tumor/normal calling ==="
echo "PATHWAY_NAME=${PATHWAY_NAME}"
echo "OBS_DIR=${OBS_DIR}"
echo "NULL_ROOT=${NULL_ROOT}"
echo "TAG=${TAG}"
echo "START=$(date)"
echo "========================================="

# ---------- observed pathway run ----------
if [[ -d "${OBS_DIR}" ]]; then
  echo "[INFO] autocall observed run: ${OBS_DIR}"
  ${PYBIN} ${ROOT}/auto_call_tumor_clusters_unsup_v2.py \
    --cna_csv "${CNA_SAMPLE}" \
    --names_txt "${OBS_DIR}/run.cells.txt" \
    --labels_tsv "${OBS_DIR}/run.labels.tsv" \
    --latent_tsv "${OBS_DIR}/run.latent.tsv" \
    --out_prefix "${OBS_DIR}/run" \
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
else
  echo "[WARN] observed dir missing: ${OBS_DIR}"
fi

# ---------- null runs ----------
for d in "${NULL_ROOT}"/rand_*; do
  [[ -d "$d" ]] || continue
  if [[ -s "$d/run.${TAG}.per_cell.tsv" ]]; then
    echo "[SKIP] already done: $d"
    continue
  fi

  echo "[INFO] autocall null run: $d"
  ${PYBIN} ${ROOT}/auto_call_tumor_clusters_unsup_v2.py \
    --cna_csv "${CNA_SAMPLE}" \
    --names_txt "$d/run.cells.txt" \
    --labels_tsv "$d/run.labels.tsv" \
    --latent_tsv "$d/run.latent.tsv" \
    --out_prefix "$d/run" \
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
done

echo "=== DONE $(date) ==="