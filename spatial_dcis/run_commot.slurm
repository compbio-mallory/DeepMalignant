#!/bin/bash
#SBATCH --job-name=commot
#SBATCH --partition=genacc_q          # change to your group's partition if you have one
#SBATCH --array=1-8
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/commot/%x_%A_%a.out
#SBATCH --error=logs/commot/%x_%A_%a.err

# Submit from gr_revision1/:
#   sbatch slurm/commot/run_commot.slurm                         # dis_thr 200 um
#   sbatch --export=ALL,DIS_THR=500 slurm/commot/run_commot.slurm  # robustness run
# Re-run single sections with --array=3,7 etc.

set -euo pipefail
cd /gpfs/research/fangroup/pb25e/malignant/gr_revision1

PY=/gpfs/home/pb25e/.conda/envs/commot/bin/python
MANIFEST=scripts/commot/manifest.tsv
DIS_THR=${DIS_THR:-200}
OUTDIR=results/commot/dis${DIS_THR}
mkdir -p "$OUTDIR" logs/commot

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

# line 1 is the header, so task N reads line N+1
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
IFS=$'\t' read -r SECTION INPUT LABELS <<< "$LINE"
[[ -z "${SECTION:-}" ]] && { echo "No manifest row for task $SLURM_ARRAY_TASK_ID"; exit 1; }

echo "task=$SLURM_ARRAY_TASK_ID section=$SECTION dis_thr=$DIS_THR host=$(hostname)"
$PY scripts/commot/run_commot.py \
    --section "$SECTION" \
    --input "$INPUT" \
    --labels "${LABELS:-}" \
    --outdir "$OUTDIR" \
    --dis-thr "$DIS_THR" \
    --top-pathways 10 \
    --n-perm 100
