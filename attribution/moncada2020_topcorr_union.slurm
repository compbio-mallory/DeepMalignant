#!/bin/bash
#SBATCH --job-name=moncada2020_topcorr_union
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=0-1

set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

DATA_DIR=datasets/moncada_et_al_2020
GENES_TXT=${DATA_DIR}/Data_Moncada2020_Pancreas/Genes.txt
SIG_GENES=signatures/master_signature_genes_unique.txt
SPLITS=${DATA_DIR}/splits_moncada2020

FULL_ROOT=/gpfs/research/fangroup/pb25e/malignant/results/autocall2_locked_v1/moncada2020/per_sample
OUT_ROOT=/gpfs/research/fangroup/pb25e/malignant/results/feature_ablation_prep/moncada2020/per_sample
TOPK=20

mkdir -p logs
mkdir -p "${OUT_ROOT}"

SAMPLES_TXT=${SPLITS}/logs/samples.txt
if [[ ! -s "$SAMPLES_TXT" ]]; then
  echo "[FATAL] missing $SAMPLES_TXT" >&2
  exit 2
fi

SID=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$SAMPLES_TXT" || true)
if [[ -z "${SID}" ]]; then
  echo "[INFO] task ${SLURM_ARRAY_TASK_ID} has no SID (past end). exiting."
  exit 0
fi

RUN_DIR=${FULL_ROOT}/${SID}
OUTDIR=${OUT_ROOT}/sample_${SID}

NPZ=/gpfs/research/fangroup/pb25e/malignant/results/autocall2_locked_v1/moncada2020/inputs/${SID}.npz
LATENT=${RUN_DIR}/run.latent.tsv
CELLS=${RUN_DIR}/run.cells.txt

mkdir -p "${OUTDIR}"

echo "=== Moncada2020 top-corr union per-sample ==="
echo "SID=${SID}"
echo "RUN_DIR=${RUN_DIR}"
echo "OUTDIR=${OUTDIR}"
echo "TOPK=${TOPK}"
echo "START=$(date)"
echo "HOST=$(hostname)"
echo "============================================="

for f in "$NPZ" "$LATENT" "$CELLS" "$GENES_TXT" "$SIG_GENES"; do
  if [[ ! -s "$f" ]]; then
    echo "[FATAL] missing or empty: $f" >&2
    exit 2
  fi
done

$PYBIN attribution_union_from_fullmodel.py \
  --npz "${NPZ}" \
  --latent_tsv "${LATENT}" \
  --cells_txt "${CELLS}" \
  --genes_txt "${GENES_TXT}" \
  --sig_genes_txt "${SIG_GENES}" \
  --top_k "${TOPK}" \
  --outdir "${OUTDIR}"

echo "=== DONE $(date) ==="