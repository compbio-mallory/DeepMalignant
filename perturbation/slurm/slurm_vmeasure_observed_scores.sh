#!/bin/bash
#SBATCH --job-name=vobs
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --partition=genacc_q
#SBATCH --array=1-100

set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
ROOT=/gpfs/research/fangroup/pb25e/malignant

: "${MANIFEST:?Need MANIFEST}"

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${MANIFEST}")
if [[ -z "${LINE}" ]]; then
  echo "[INFO] no line for task ${SLURM_ARRAY_TASK_ID}; exiting"
  exit 0
fi

IFS=$'\t' read -r kind dataset sample pathway gene_count baseline perturbed out_json <<< "${LINE}"

echo "=== observed v-measure scoring ==="
echo "kind=${kind}"
echo "dataset=${dataset}"
echo "sample=${sample}"
echo "pathway=${pathway}"
echo "baseline=${baseline}"
echo "perturbed=${perturbed}"
echo "out_json=${out_json}"
echo "================================="

mkdir -p "$(dirname "${out_json}")"

if [[ "${kind}" == "cna" ]]; then
  GC_ARG=()
else
  GC_ARG=(--gene_count "${gene_count}")
fi

"${PYBIN}" "${ROOT}/score_pathway_perturbation_vmeasure_final_binary.py" \
  --baseline_per_cell "${baseline}" \
  --perturbed_per_cell "${perturbed}" \
  --pathway_name "${pathway}" \
  "${GC_ARG[@]}" \
  --out_json "${out_json}"