#!/bin/bash
#SBATCH --job-name=scf_qian2020_ps
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=0-6

set -euo pipefail

REPO="/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder"
PYBIN="/gpfs/home/pb25e/.conda/envs/scf/bin/python"
CKP="${REPO}/checkpoints/sc_pretrain_article.pkl"

SAMPLES=(42 43 47 49 51 53 54)
SID="${SAMPLES[$SLURM_ARRAY_TASK_ID]}"
SAMPLE="sample_${SID}"

RAW="${REPO}/inputs/per_sample/qian2020/raw/${SAMPLE}_raw.h5ad"
TFILE="${REPO}/inputs/per_sample/qian2020/T/${SAMPLE}_raw_T.h5ad"

PRED="${REPO}/results/per_sample/qian2020/pred/${SAMPLE}.cancerfinder_thr0.5.csv"
MERGED="${REPO}/results/per_sample/qian2020/merged/${SAMPLE}.eval_merged.csv"
METRICS="${REPO}/results/per_sample/qian2020/metrics/${SAMPLE}.metrics.tsv"

CELLS_CSV="/gpfs/research/fangroup/pb25e/malignant/datasets/qian_et_al_2020/splits_qian2020/cells_csv/Cells.${SAMPLE}.csv"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

cd "${REPO}"

test -x "${PYBIN}"
test -f "${CKP}"
test -f "${RAW}"
test -f "${CELLS_CSV}"

mkdir -p "${REPO}/inputs/per_sample/qian2020/T" \
         "${REPO}/results/per_sample/qian2020/pred" \
         "${REPO}/results/per_sample/qian2020/merged" \
         "${REPO}/results/per_sample/qian2020/metrics"

# 1) transpose if needed
if [[ ! -f "${TFILE}" ]]; then
  "${PYBIN}" scripts/transpose_h5ad.py "${RAW}" "${TFILE}"
fi

# 2) inference
"${PYBIN}" -u infer.py \
  --ckp "${CKP}" \
  --matrix "${TFILE}" \
  --out "${PRED}" \
  --threshold 0.5

# 3) eval vs per-sample truth
"${PYBIN}" scripts/eval_cancerfinder_vs_truth.py \
  --pred_csv "${PRED}" \
  --cells_csv "${CELLS_CSV}" \
  --out_csv "${MERGED}"

# 4) metrics tsv
"${PYBIN}" scripts/metrics_to_tsv.py \
  --merged_csv "${MERGED}" \
  --dataset qian2020 \
  --sample "${SAMPLE}" \
  --out_tsv "${METRICS}"

echo "[DONE] ${SAMPLE}"
