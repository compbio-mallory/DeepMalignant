#!/bin/bash
#SBATCH --job-name=crcp_eval
#SBATCH --partition=genacc_q
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
SAMPLE="${SAMPLE:?set SAMPLE}"
SECTION="${SECTION:?set SECTION}"
CLEAR="${CLEAR:?set CLEAR}"
EVAL_PY="${EVAL_PY:?set EVAL_PY}"
REV=/gpfs/research/fangroup/pb25e/malignant/gr_revision1
PRED="$REV/results/visium_r3q6/crc_panel/predictions_before_evaluation.tsv"

# Gate: no evaluation unless the label-free prediction for this section is already recorded.
if ! awk -F'\t' -v s="$SAMPLE" 'NR > 1 && $1 == s {found = 1} END {exit !found}' "$PRED"; then
  echo "BLOCKED: no recorded prediction for $SAMPLE in $PRED"
  exit 1
fi

"$EVAL_PY" -u "$REV/scripts/visium_r3q6/crc_panel/panel_evaluate_and_plot.py" "$SAMPLE" "$SECTION" "$CLEAR"
"$EVAL_PY" -u "$REV/scripts/visium_r3q6/crc_panel/panel_extra_metrics.py" "$SAMPLE"
echo "EVALUATION COMPLETED: $SAMPLE"
