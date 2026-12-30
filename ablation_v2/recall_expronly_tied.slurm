#!/bin/bash
#SBATCH --job-name=recall_expronly_tied
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=0-1

set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
CALLER=gr_revision1/v2_model/auto_call_tumor_clusters_unsup_v2_tied.py
TAG=autocall2_tied
SAMPLES=(PDAC_A PDAC_B); SID=${SAMPLES[$SLURM_ARRAY_TASK_ID]}
SPLITS=datasets/moncada_et_al_2020/splits_moncada2020
CNA_SAMPLE=${SPLITS}/cna/CNA.sample_${SID}.csv
CELLS_CSV_SAMPLE=${SPLITS}/cells_csv/Cells.sample_${SID}.csv

for SEED in 42 43 44 45 46; do
  if [[ $SEED == 42 ]]; then PFX=results/ablation_expronly/moncada2020/per_sample/sample_${SID}/run
  else PFX=gr_revision1/results/moncada2020_5seeds/expr_only/${SID}/seed_${SEED}/run; fi
  for f in "${PFX}.cells.txt" "${PFX}.labels.tsv" "${PFX}.latent.tsv"; do test -s "$f" || { echo "[skip] missing $f"; continue 2; }; done
  $PYBIN "$CALLER" --cna_csv "$CNA_SAMPLE" --names_txt "${PFX}.cells.txt" --labels_tsv "${PFX}.labels.tsv" \
    --latent_tsv "${PFX}.latent.tsv" --out_prefix "$PFX" --allow_missing_cna --center_mode none \
    --cna_burden_mode mean_abs --cluster_stat median --log1p_cna --tumor_posterior_thr 0.5 --auto_refine \
    --also_refine_big_normals --topk_big_normals 1 --min_cluster_size_refine 500 --max_refine_clusters 3 \
    --ambig_delta 0.12 --k_auto --k_min 2 --k_max 10 --seed "$SEED" --tag "$TAG"
  $PYBIN eval_unsup_tumor_clusters.py --cells_csv "$CELLS_CSV_SAMPLE" --names_txt "${PFX}.cells.txt" \
    --labels_tsv "${PFX}.${TAG}.labels.tsv" --tumor_clusters_txt "${PFX}.${TAG}.tumor_clusters.txt" --out_prefix "${PFX}.${TAG}"
  echo "$SID seed=$SEED $(grep -o 'precision=.*' ${PFX}.${TAG}.unsup_cluster_tumor_eval.summary.txt)"
done
