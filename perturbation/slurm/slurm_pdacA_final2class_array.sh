#!/bin/bash
#SBATCH --job-name=pdacA_final2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-8

set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
ROOT=/gpfs/research/fangroup/pb25e/malignant
TAG=final2class_v1
NPROC=4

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

CNA_SAMPLE=${ROOT}/datasets/moncada_et_al_2020/splits_moncada2020/cna/CNA.sample_PDAC_A.csv
CELLS_CSV=${ROOT}/datasets/moncada_et_al_2020/splits_moncada2020/cells_csv/Cells.sample_PDAC_A.csv
BASELINE_PER_CELL=${ROOT}/results/autocall2_locked_v1/moncada2020/per_sample/PDAC_A/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv

OBS_DIR=${ROOT}/results/pathway_perturbation/moncada2020/PDAC_A/${PATHWAY_NAME}
NULL_ROOT=${ROOT}/results/pathway_null_pdacA/${PATHWAY_NAME}
OUT_ROOT=${ROOT}/results/pathway_null_pdacA_final_binary/${PATHWAY_NAME}

mkdir -p logs "${OUT_ROOT}"

echo "=== PDAC_A final 2-class null model ==="
echo "PATHWAY_NAME=${PATHWAY_NAME}"
echo "GENE_COUNT=${GENE_COUNT}"
echo "OBS_DIR=${OBS_DIR}"
echo "NULL_ROOT=${NULL_ROOT}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "HOST=$(hostname)"
echo "START=$(date)"
echo "======================================"

run_autocall_eval () {
  local WORKDIR="$1"

  if [[ ! -s "${WORKDIR}/run.cells.txt" || ! -s "${WORKDIR}/run.labels.tsv" || ! -s "${WORKDIR}/run.latent.tsv" ]]; then
    echo "[WARN] skipping ${WORKDIR}: missing run inputs" >&2
    return 0
  fi

  # Step 1: autocall
  if [[ ! -s "${WORKDIR}/run.${TAG}.labels.tsv" ]]; then
    echo "[CALL] ${WORKDIR}"
    "${PYBIN}" "${ROOT}/auto_call_tumor_clusters_unsup_v2.py" \
      --cna_csv "${CNA_SAMPLE}" \
      --names_txt "${WORKDIR}/run.cells.txt" \
      --labels_tsv "${WORKDIR}/run.labels.tsv" \
      --latent_tsv "${WORKDIR}/run.latent.tsv" \
      --out_prefix "${WORKDIR}/run" \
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
    echo "[SKIP] autocall exists: ${WORKDIR}/run.${TAG}.labels.tsv"
  fi

  # Step 2: eval -> produces pred_is_tumor
  if [[ ! -s "${WORKDIR}/run.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv" ]]; then
    echo "[EVAL] ${WORKDIR}"
    "${PYBIN}" "${ROOT}/eval_unsup_tumor_clusters.py" \
      --cells_csv "${CELLS_CSV}" \
      --names_txt "${WORKDIR}/run.cells.txt" \
      --labels_tsv "${WORKDIR}/run.${TAG}.labels.tsv" \
      --tumor_clusters_txt "${WORKDIR}/run.${TAG}.tumor_clusters.txt" \
      --out_prefix "${WORKDIR}/run.${TAG}"
  else
    echo "[SKIP] eval exists: ${WORKDIR}/run.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv"
  fi
}

# observed run
run_autocall_eval "${OBS_DIR}"

# null runs, small parallel batches
job_count=0
for d in "${NULL_ROOT}"/rand_*; do
  [[ -d "$d" ]] || continue
  run_autocall_eval "$d" &
  job_count=$((job_count + 1))
  if (( job_count % NPROC == 0 )); then
    wait
  fi
done
wait

OBS_PER_CELL="${OBS_DIR}/run.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv"
NULL_FILES=( "${NULL_ROOT}"/rand_*/run.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv )

if [[ ! -s "${OBS_PER_CELL}" ]]; then
  echo "[FATAL] missing observed eval per-cell file: ${OBS_PER_CELL}" >&2
  exit 2
fi
if [[ ${#NULL_FILES[@]} -eq 0 ]]; then
  echo "[FATAL] no null eval per-cell files found under ${NULL_ROOT}" >&2
  exit 2
fi

"${PYBIN}" "${ROOT}/score_null_vs_observed_pdacA_final_binary.py" \
  --baseline_per_cell "${BASELINE_PER_CELL}" \
  --observed_per_cell "${OBS_PER_CELL}" \
  --null_per_cell_paths "${NULL_FILES[@]}" \
  --pathway_name "${PATHWAY_NAME}" \
  --gene_count "${GENE_COUNT}" \
  --out_json "${OUT_ROOT}/summary.json" \
  --out_tsv "${OUT_ROOT}/null_scores.tsv"

echo "=== DONE $(date) ==="