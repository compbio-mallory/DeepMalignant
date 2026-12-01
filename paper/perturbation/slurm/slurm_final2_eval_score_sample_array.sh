#!/bin/bash
#SBATCH --job-name=final2score
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=0-8

set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
ROOT=/gpfs/research/fangroup/pb25e/malignant
TAG=final2class_v1

: "${BASELINE_PER_CELL:?Need BASELINE_PER_CELL}"
: "${OBS_ROOT:?Need OBS_ROOT}"
: "${NULL_BASE:?Need NULL_BASE}"
: "${SUMMARY_ROOT:?Need SUMMARY_ROOT}"
: "${CELLS_CSV_FULL:?Need CELLS_CSV_FULL}"
: "${CNA_SAMPLE:?Need CNA_SAMPLE}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

PATHWAYS=(
  normal_enriched
  Invasion
  DNA_damage
  DNA_repair
  Cell_Cycle
  enabling_replicative_immortality
  resisting_cell_death
  evading_growth_supressors
  genome_instability_and_mutation
)

GENE_COUNTS=(
  15
  97
  110
  119
  137
  275
  436
  926
  1105
)

IDX=${SLURM_ARRAY_TASK_ID}
PATHWAY_NAME=${PATHWAYS[$IDX]}
GENE_COUNT=${GENE_COUNTS[$IDX]}

OBS_DIR=${OBS_ROOT}/${PATHWAY_NAME}
NULL_ROOT=${NULL_BASE}/${PATHWAY_NAME}
OUT_DIR=${SUMMARY_ROOT}/${PATHWAY_NAME}
mkdir -p logs "${OUT_DIR}"

echo "=== final2 eval+score ==="
echo "PATHWAY_NAME=${PATHWAY_NAME}"
echo "GENE_COUNT=${GENE_COUNT}"
echo "OBS_DIR=${OBS_DIR}"
echo "NULL_ROOT=${NULL_ROOT}"
echo "OUT_DIR=${OUT_DIR}"
echo "START=$(date)"
echo "========================="

run_observed_if_needed () {
  local WD="$1"

  if [[ ! -s "${WD}/run.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv" ]]; then
    "${PYBIN}" "${ROOT}/auto_call_tumor_clusters_unsup_v2.py" \
      --cna_csv "${CNA_SAMPLE}" \
      --names_txt "${WD}/run.cells.txt" \
      --labels_tsv "${WD}/run.labels.tsv" \
      --latent_tsv "${WD}/run.latent.tsv" \
      --out_prefix "${WD}/run" \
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
      --cells_csv "${CELLS_CSV_FULL}" \
      --names_txt "${WD}/run.cells.txt" \
      --labels_tsv "${WD}/run.${TAG}.labels.tsv" \
      --tumor_clusters_txt "${WD}/run.${TAG}.tumor_clusters.txt" \
      --out_prefix "${WD}/run.${TAG}"
  fi
}

run_observed_if_needed "${OBS_DIR}"

NULL_FILES=( "${NULL_ROOT}"/rand_*/run.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv )

VALID_NULL_FILES=()
for f in "${NULL_FILES[@]}"; do
  [[ -s "$f" ]] && VALID_NULL_FILES+=("$f")
done

if [[ ! -s "${OBS_DIR}/run.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv" ]]; then
  echo "[FATAL] missing observed final-binary file for ${PATHWAY_NAME}" >&2
  exit 2
fi

if [[ ${#VALID_NULL_FILES[@]} -eq 0 ]]; then
  echo "[FATAL] no null files found for ${PATHWAY_NAME}" >&2
  exit 2
fi

"${PYBIN}" "${ROOT}/score_null_vs_observed_pdacA_final_binary.py" \
  --baseline_per_cell "${BASELINE_PER_CELL}" \
  --observed_per_cell "${OBS_DIR}/run.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv" \
  --null_per_cell_paths "${VALID_NULL_FILES[@]}" \
  --pathway_name "${PATHWAY_NAME}" \
  --gene_count "${GENE_COUNT}" \
  --out_json "${OUT_DIR}/summary.json" \
  --out_tsv "${OUT_DIR}/null_scores.tsv"

echo "=== DONE $(date) ==="