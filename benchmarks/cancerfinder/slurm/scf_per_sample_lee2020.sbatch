#!/bin/bash
#SBATCH --job-name=scf_lee2020_ps
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=0-13

set -euo pipefail

REPO="/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder"
PYBIN="/gpfs/home/pb25e/.conda/envs/scf/bin/python"
CKP="${REPO}/checkpoints/sc_pretrain_article.pkl"

SAMPLES=(SMC01 SMC02 SMC04 SMC07 SMC08 SMC09 SMC11 SMC14 SMC15 SMC16 SMC18 SMC20 SMC21 SMC23)
SAMPLE="${SAMPLES[$SLURM_ARRAY_TASK_ID]}"

RAW="${REPO}/inputs/per_sample/lee2020/raw/sample_${SAMPLE}_raw.h5ad"
TFILE="${REPO}/inputs/per_sample/lee2020/T/sample_${SAMPLE}_raw_T.h5ad"

PRED="${REPO}/results/per_sample/lee2020/pred/sample_${SAMPLE}.cancerfinder_thr0.5.csv"
MERGED="${REPO}/results/per_sample/lee2020/merged/sample_${SAMPLE}.eval_merged.csv"
METRICS="${REPO}/results/per_sample/lee2020/metrics/sample_${SAMPLE}.metrics.tsv"

CELLS_CSV="/gpfs/research/fangroup/pb25e/malignant/datasets/lee_et_al_2020/splits_lee2020/cells_csv/Cells.sample_${SAMPLE}.csv"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

cd "${REPO}"

test -x "${PYBIN}"
test -f "${CKP}"
test -f "${RAW}"
test -f "${CELLS_CSV}"

mkdir -p "${REPO}/inputs/per_sample/lee2020/T" \
         "${REPO}/results/per_sample/lee2020/pred" \
         "${REPO}/results/per_sample/lee2020/merged" \
         "${REPO}/results/per_sample/lee2020/metrics"

if [[ ! -f "${TFILE}" ]]; then
  "${PYBIN}" scripts/transpose_h5ad.py "${RAW}" "${TFILE}"
fi

"${PYBIN}" -u infer.py \
  --ckp "${CKP}" \
  --matrix "${TFILE}" \
  --out "${PRED}" \
  --threshold 0.5

"${PYBIN}" scripts/eval_cancerfinder_vs_truth.py \
  --pred_csv "${PRED}" \
  --cells_csv "${CELLS_CSV}" \
  --out_csv "${MERGED}"

"${PYBIN}" scripts/metrics_to_tsv.py \
  --merged_csv "${MERGED}" \
  --dataset lee2020 \
  --sample "sample_${SAMPLE}" \
  --out_tsv "${METRICS}"

echo "[DONE] sample_${SAMPLE}"