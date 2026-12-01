#!/bin/bash
# Submit the CRC Visium panel: one dependency chain per eligible, not-yet-run section.
# Usage:  EVAL_PY=/path/to/python bash submit_panel.sh          (DRY_RUN=1 to only print)
set -euo pipefail

ROOT="${DM_ROOT:-/gpfs/research/fangroup/pb25e/malignant}"
REV="$ROOT/gr_revision1"
PUB="$REV/external/DeepMalignant_github"
P="$REV/results/visium_r3q6/tls_panel"
S="$REV/scripts/visium_r3q6/tls_panel"
SL="$REV/slurm/visium_r3q6/tls_panel"
LOG="$REV/logs/visium_r3q6/tls_panel"
PY="${PANEL_PY:-/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python}"
EVAL_PY="${EVAL_PY:?set EVAL_PY to the python that ran crc_annotated/evaluate_and_plot.py}"
DRY="${DRY_RUN:-0}"
EXPECTED_COMMIT=c72532aa1b9a3b4ef2566007936931389d6b4bca

echo "== Checks before submission =="
test "$(git -C "$PUB" rev-parse HEAD)" = "$EXPECTED_COMMIT" || { echo "public DeepMalignant commit differs"; exit 1; }
git -C "$PUB" diff --quiet -- && git -C "$PUB" diff --cached --quiet -- || { echo "public DeepMalignant source modified"; exit 1; }
for f in PROTOCOL.md panel_eligibility.tsv label_mapping_used.tsv; do
  cmp -s "$P/$f" "$S/$f" || { echo "$f differs between results and committed copy"; exit 1; }
  git -C "$REV" diff --quiet -- "$S/$f" || { echo "$f has uncommitted changes"; exit 1; }
  git -C "$REV" ls-files --error-unmatch "$S/$f" >/dev/null || { echo "$f not committed"; exit 1; }
done
"$EVAL_PY" -c "import anndata, sklearn, matplotlib" || { echo "EVAL_PY lacks anndata/sklearn/matplotlib"; exit 1; }
if [ -s "$P/predictions_before_evaluation.tsv" ]; then
  echo "predictions_before_evaluation.tsv already exists; not resubmitting over it"; exit 1
fi

# Eligible sections that have not been run yet; plus a barcode preflight (labels vs counts).
ROWS_TXT=$("$PY" - "$ROOT" <<'PYEOF'
import sys, gzip
from pathlib import Path
import pandas as pd
root = Path(sys.argv[1])
st = root / 'gr_revision1/results/visium_r3q6'
tab = pd.read_csv(st / 'tls_panel/panel_eligibility.tsv', sep='\t')
tab = tab[tab.eligible & ~tab.already_run]
bad = []
for r in tab.itertuples():
    src = root / 'datasets/visium_r3q6/tls_kidney_lung/extracted/TLS_VISIUM_USZ/10x_Visium' / r.section / 'filtered_feature_bc_matrix/barcodes.tsv.gz'
    bcs = set(pd.read_csv(src, header=None)[0].astype(str))
    ann = set(pd.read_csv(st / r.results_dir / 'pathologist_annotations.tsv', sep='\t').Barcode.astype(str))
    if bcs != ann:
        bad.append(f'{r.section}: counts {len(bcs)} vs labels {len(ann)}, shared {len(bcs & ann)}')
    print(f'{r.results_dir}\t{r.section}\t{r.n_Tumor + r.n_Normal}')
if bad:
    print('BARCODE MISMATCH\n' + '\n'.join(bad), file=sys.stderr)
    sys.exit(3)
PYEOF
)
mapfile -t ROWS <<< "$ROWS_TXT"
echo "sections to submit: ${#ROWS[@]}"

sub() {
  if [ "$DRY" = "1" ]; then echo "sbatch $*" >&2; echo "$((RANDOM + 100000))"
  else sbatch --parsable "$@" | cut -d';' -f1; fi
}

mkdir -p "$LOG"
[ "$DRY" = "1" ] || printf 'sample\tprepare\tcopykat\tgraphs\ttrain\tbenchmarks\tcheck\tevaluate\n' > "$P/submitted_jobs.tsv"
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r slug section clear <<< "$row"
  L="$LOG/$slug"; mkdir -p "$L"
  E="--export=ALL,SAMPLE=$slug,SECTION=$section,CLEAR=$clear,EVAL_PY=$EVAL_PY"
  j1=$(sub $E -J "p1_$slug" -o "$L/prepare_%j.out" -e "$L/prepare_%j.err" "$SL/prepare_inputs.sbatch")
  j2=$(sub $E -J "p2_$slug" --mem=80G --time=08:00:00 --dependency=afterok:$j1 -o "$L/copykat_%j.out" -e "$L/copykat_%j.err" "$SL/copykat.sbatch")
  j3=$(sub $E -J "p3_$slug" --mem=32G --time=03:00:00 --dependency=afterok:$j2 -o "$L/graphs_%j.out" -e "$L/graphs_%j.err" "$SL/prepare_graphs.sbatch")
  j4=$(sub $E -J "p4_$slug" --mem=32G --time=06:00:00 --dependency=afterok:$j3 -o "$L/train_%A_%a.out" -e "$L/train_%A_%a.err" "$SL/train_models.sbatch")
  j5=$(sub $E -J "p5_$slug" --mem=32G --time=04:00:00 --dependency=afterok:$j3 -o "$L/rna_%A_%a.out" -e "$L/rna_%A_%a.err" "$SL/rna_benchmarks.sbatch")
  j6=$(sub $E -J "p6_$slug" --dependency=afterok:$j4 -o "$L/check_%j.out" -e "$L/check_%j.err" "$SL/applicability.sbatch")
  j7=$(sub $E -J "p7_$slug" --dependency=afterok:$j4:$j5:$j6 -o "$L/eval_%j.out" -e "$L/eval_%j.err" "$SL/evaluate.sbatch")
  echo "$slug: $j1 $j2 $j3 $j4 $j5 $j6 $j7"
  [ "$DRY" = "1" ] || printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$slug" $j1 $j2 $j3 $j4 $j5 $j6 $j7 >> "$P/submitted_jobs.tsv"
done
echo "done"
