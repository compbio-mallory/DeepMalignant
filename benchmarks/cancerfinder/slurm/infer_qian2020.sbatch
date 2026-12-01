#!/bin/bash
#SBATCH --job-name=scf_qian2020
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder/logs/%x_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder/logs/%x_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=genacc_q

set -euo pipefail

REPO="/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder"
PYBIN="/gpfs/home/pb25e/.conda/envs/scf/bin/python"

CKP="${REPO}/checkpoints/sc_pretrain_article.pkl"
IN_H5AD="/gpfs/research/fangroup/pb25e/malignant/benchmark/SequencingCancerFinder/inputs/qian2020_breast_raw_T.h5ad"
OUT_CSV="${REPO}/results/qian2020_breast_cancerfinder_thr0.5.csv"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

cd "${REPO}"

echo "[INFO] job=${SLURM_JOB_NAME} id=${SLURM_JOB_ID}"
echo "[INFO] python=${PYBIN}"
echo "[INFO] checkpoint=${CKP}"
echo "[INFO] input=${IN_H5AD}"
echo "[INFO] output=${OUT_CSV}"

test -x "${PYBIN}"
test -f "${CKP}"
test -f "${IN_H5AD}"

"${PYBIN}" -u infer.py \
  --ckp "${CKP}" \
  --matrix "${IN_H5AD}" \
  --out "${OUT_CSV}" \
  --threshold 0.5