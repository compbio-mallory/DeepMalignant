#!/bin/bash
#SBATCH --job-name=vnull
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --partition=genacc_q
#SBATCH --array=1-36

set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
ROOT=/gpfs/research/fangroup/pb25e/malignant

: "${MANIFEST:?Need MANIFEST}"

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${MANIFEST}")
if [[ -z "${LINE}" ]]; then
  echo "[INFO] no line for task ${SLURM_ARRAY_TASK_ID}; exiting"
  exit 0
fi

IFS=$'\t' read -r sample_tag pathway gene_count baseline observed null_root out_root <<< "${LINE}"

echo "=== null v-measure summary ==="
echo "sample_tag=${sample_tag}"
echo "pathway=${pathway}"
echo "gene_count=${gene_count}"
echo "baseline=${baseline}"
echo "observed=${observed}"
echo "null_root=${null_root}"
echo "out_root=${out_root}"
echo "=============================="

mkdir -p "${out_root}"

mapfile -t NULL_PATHS < <(find "${null_root}" -path "*/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv" | sort)

if [[ "${#NULL_PATHS[@]}" -eq 0 ]]; then
  echo "[FATAL] no null per-cell files found under ${null_root}" >&2
  exit 2
fi

"${PYBIN}" "${ROOT}/score_null_vs_observed_final_binary_vmeasure.py" \
  --baseline_per_cell "${baseline}" \
  --observed_per_cell "${observed}" \
  --null_per_cell_paths "${NULL_PATHS[@]}" \
  --pathway_name "${pathway}" \
  --gene_count "${gene_count}" \
  --out_json "${out_root}/summary.json" \
  --out_tsv "${out_root}/null_scores.tsv"