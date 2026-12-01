#!/bin/bash
#SBATCH --job-name=scf_gao2021_ps
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=0-3

set -euo pipefail

REPO="/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder"
PYBIN="/gpfs/home/pb25e/.conda/envs/scf/bin/python"
CKP="${REPO}/checkpoints/sc_pretrain_article.pkl"

SAMPLES=(DCIS1 TNBC1 TNBC2 TNBC3)
SAMPLE="${SAMPLES[$SLURM_ARRAY_TASK_ID]}"

RAW="${REPO}/inputs/per_sample/gao2021/raw/${SAMPLE}_raw.h5ad"
TFILE="${REPO}/inputs/per_sample/gao2021/T/${SAMPLE}_raw_T.h5ad"

PRED="${REPO}/results/per_sample/gao2021/pred/${SAMPLE}.cancerfinder_thr0.5.csv"
MERGED="${REPO}/results/per_sample/gao2021/merged/${SAMPLE}.eval_merged.csv"
METRICS="${REPO}/results/per_sample/gao2021/metrics/${SAMPLE}.metrics.tsv"

CELLS_CSV="/gpfs/research/fangroup/pb25e/malignant/datasets/gao_et_al_2021/splits_gao2021/cells_csv/Cells.sample_${SAMPLE}.csv"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

cd "${REPO}"

test -x "${PYBIN}"
test -f "${CKP}"
test -f "${RAW}"
test -f "${CELLS_CSV}"

mkdir -p "${REPO}/inputs/per_sample/gao2021/T" \
         "${REPO}/results/per_sample/gao2021/pred" \
         "${REPO}/results/per_sample/gao2021/merged" \
         "${REPO}/results/per_sample/gao2021/metrics"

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
  --dataset gao2021 \
  --sample "${SAMPLE}" \
  --out_tsv "${METRICS}"

echo "[DONE] ${SAMPLE}"
