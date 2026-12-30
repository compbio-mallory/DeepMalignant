#!/bin/bash
#SBATCH --job-name=recall_ninit10
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=0-32

# Re-run tumor calling (GMM with n_init=10) + evaluation on existing latents; no retraining.
# RESDIR env var selects which run to re-call: v2_all (default) or v2const_all.
set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
CALLER=${CALLER:-pipeline/auto_call_tumor_clusters.py}
RESDIR=${RESDIR:-v2_all}
TAG=${TAG:-autocall2_tied}

LINE=$(tail -n +2 gr_revision1/scripts/v2_all/manifest.tsv | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
IFS=$'\t' read -r DS SID INPUT_NPZ CELLS_SAMPLE CNA_SAMPLE <<< "$LINE"
MINREF=500; [[ "$DS" == "qian2020" ]] && MINREF=800

for SEED in 42 43 44 45 46; do
  PFX=gr_revision1/results/${RESDIR}/${DS}/${SID}/seed_${SEED}/run
  test -s "${PFX}.latent.tsv" || { echo "missing ${PFX}.latent.tsv"; continue; }
  "$PYBIN" "$CALLER" \
    --cna_csv "$CNA_SAMPLE" --names_txt "${PFX}.cells.txt" --labels_tsv "${PFX}.labels.tsv" \
    --latent_tsv "${PFX}.latent.tsv" --out_prefix "$PFX" --allow_missing_cna \
    --center_mode none --cna_burden_mode mean_abs --cluster_stat median --log1p_cna \
    --tumor_posterior_thr 0.5 --auto_refine --also_refine_big_normals --topk_big_normals 1 \
    --min_cluster_size_refine "$MINREF" --max_refine_clusters 3 --ambig_delta 0.12 \
    --k_auto --k_min 2 --k_max 10 --seed "$SEED" --tag "$TAG"
  "$PYBIN" eval_unsup_tumor_clusters.py \
    --cells_csv "$CELLS_SAMPLE" --names_txt "${PFX}.cells.txt" \
    --labels_tsv "${PFX}.${TAG}.labels.tsv" --tumor_clusters_txt "${PFX}.${TAG}.tumor_clusters.txt" \
    --out_prefix "${PFX}.${TAG}"
  echo "$DS $SID seed=$SEED $(grep -o 'precision=.*' ${PFX}.${TAG}.unsup_cluster_tumor_eval.summary.txt)"
done
