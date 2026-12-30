#!/bin/bash
#SBATCH --job-name=GBM_prev_eval_ext
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_gse185269/eval_ext_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_gse185269/eval_ext_%A_%a.err
#SBATCH --partition=genacc_q

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
EXP="$REV/results/sensitivity_gse185269/prevalence_v1"

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

FULL_CNA="$REV/results/gse185269/inputs/GSE185269_CopyKAT_CNA_cells_by_bins.csv"

: "${SLURM_ARRAY_TASK_ID:?Submit as a SLURM array}"

RID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" \
    "$EXP/run_ids_ext.txt")

test -n "$RID"

PFX="$EXP/runs_v2/$RID/deepmalignant"
TAG=autocall2_tied

EVAL="$EXP/runs_v2/$RID/evaluation.json"
META="${PFX}.${TAG}.meta.json"

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== PREVALENCE EVALUATION ==="
echo "Run: $RID"
echo "Host: $(hostname)"
echo "Start: $(date)"

# Never overwrite completed runs.
if [[ -s "$EVAL" ]]; then
    echo "Evaluation already exists: $EVAL"
    echo "Skipping completed condition."
    exit 0
fi

# Require training outputs.
for EXT in cells.txt labels.tsv latent.tsv meta.json; do
    test -s "${PFX}.${EXT}" || {
        echo "ERROR: Missing model output ${PFX}.${EXT}"
        exit 1
    }
done

test -s "$FULL_CNA"

# Protect against partial or accidental reruns.
if [[ -e "$META" ]]; then
    echo "Existing malignant-calling output detected."
    echo "Will evaluate existing predictions if complete."
else
    cd "$ROOT"

    "$PYBIN" -u $REV/v2_model/auto_call_tumor_clusters_unsup_v2_tied.py \
      --cna_csv "$FULL_CNA" \
      --names_txt "${PFX}.cells.txt" \
      --labels_tsv "${PFX}.labels.tsv" \
      --latent_tsv "${PFX}.latent.tsv" \
      --out_prefix "$PFX" \
      --allow_missing_cna \
      --center_mode none \
      --cna_burden_mode mean_abs \
      --cluster_stat median \
      --log1p_cna \
      --tumor_posterior_thr 0.5 \
      --auto_refine \
      --min_cluster_size_refine 500 \
      --max_refine_clusters 3 \
      --ambig_delta 0.12 \
      --also_refine_big_normals \
      --topk_big_normals 1 \
      --k_auto \
      --k_min 2 \
      --k_max 10 \
      --k_fixed 2 \
      --seed 42 \
      --tag "$TAG"
fi

test -s "$META"
test -s "${PFX}.${TAG}.per_cell.tsv"
test -s "${PFX}.${TAG}.tumor_clusters.txt"

cd "$ROOT"

"$PYBIN" -u \
  "$REV/scripts/sensitivity_gse185269/03_evaluate_prevalence_v2.py" \
  --run_id "$RID"

test -s "$EVAL"

echo "=== COMPLETE: $RID ==="
echo "End: $(date)"
