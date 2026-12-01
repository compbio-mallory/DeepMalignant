#!/bin/bash
# Resubmit one CRC-panel section from a given step after a technical failure.
# Usage: EVAL_PY=... bash resume_panel.sh <sample> <copykat|graphs|evaluate>   (DRY_RUN=1 to print)
set -euo pipefail
ROOT="${DM_ROOT:-/gpfs/research/fangroup/pb25e/malignant}"
REV="$ROOT/gr_revision1"
P="$REV/results/visium_r3q6/tls_panel"
SL="$REV/slurm/visium_r3q6/tls_panel"
LOG="$REV/logs/visium_r3q6/tls_panel"
EVAL_PY="${EVAL_PY:?set EVAL_PY}"
DRY="${DRY_RUN:-0}"
slug="${1:?sample}"; step="${2:?step}"

row=$(awk -F'\t' -v s="$slug" '$3 == s {print $1 "\t" $5 "\t" $6}' "$P/panel_eligibility.tsv")
[ -n "$row" ] || { echo "unknown sample $slug"; exit 1; }
IFS=$'\t' read -r section nt nn <<< "$row"
clear=$((nt + nn))
has_pred=0
awk -F'\t' -v s="$slug" 'NR > 1 && $1 == s {f = 1} END {exit !f}' "$P/predictions_before_evaluation.tsv" 2>/dev/null && has_pred=1
if [ "$step" != "evaluate" ] && [ "$has_pred" = 1 ]; then
  echo "REFUSED: $slug already has a recorded prediction; only 'evaluate' may be resumed"; exit 1
fi
if [ "$step" = "evaluate" ] && [ "$has_pred" = 0 ]; then
  echo "REFUSED: $slug has no recorded prediction yet"; exit 1
fi

sub() {
  if [ "$DRY" = "1" ]; then echo "sbatch $*" >&2; echo "$((RANDOM + 100000))"
  else sbatch --parsable "$@" | cut -d';' -f1; fi
}
L="$LOG/$slug"; mkdir -p "$L"
E="--export=ALL,SAMPLE=$slug,SECTION=$section,CLEAR=$clear,EVAL_PY=$EVAL_PY"
dep=""; j2=-; j3=-; j4=-; j5=-; j6=-
case "$step" in
  copykat)
    j2=$(sub $E -J "p2_$slug" --mem=80G --time=08:00:00 -o "$L/copykat_%j.out" -e "$L/copykat_%j.err" "$SL/copykat.sbatch")
    dep="--dependency=afterok:$j2" ;&
  graphs)
    j3=$(sub $E -J "p3_$slug" $dep --mem=32G --time=03:00:00 -o "$L/graphs_%j.out" -e "$L/graphs_%j.err" "$SL/prepare_graphs.sbatch")
    j4=$(sub $E -J "p4_$slug" --dependency=afterok:$j3 --mem=32G --time=06:00:00 -o "$L/train_%A_%a.out" -e "$L/train_%A_%a.err" "$SL/train_models.sbatch")
    j5=$(sub $E -J "p5_$slug" --dependency=afterok:$j3 --mem=32G --time=04:00:00 -o "$L/rna_%A_%a.out" -e "$L/rna_%A_%a.err" "$SL/rna_benchmarks.sbatch")
    j6=$(sub $E -J "p6_$slug" --dependency=afterok:$j4 -o "$L/check_%j.out" -e "$L/check_%j.err" "$SL/applicability.sbatch")
    dep="--dependency=afterok:$j4:$j5:$j6" ;;
  evaluate) ;;
  *) echo "step must be copykat, graphs or evaluate"; exit 1 ;;
esac
j7=$(sub $E -J "p7_$slug" $dep -o "$L/eval_%j.out" -e "$L/eval_%j.err" "$SL/evaluate.sbatch")
echo "$slug from $step: copykat=$j2 graphs=$j3 train=$j4 bench=$j5 check=$j6 eval=$j7"
if [ "$DRY" != "1" ]; then
  [ -s "$P/resubmitted_jobs.tsv" ] || printf 'utc\tsample\tfrom_step\tcopykat\tgraphs\ttrain\tbenchmarks\tcheck\tevaluate\treason\n' > "$P/resubmitted_jobs.tsv"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%MZ)" "$slug" "$step" $j2 $j3 $j4 $j5 $j6 $j7 \
    "${REASON:-technical failure}" >> "$P/resubmitted_jobs.tsv"
fi
