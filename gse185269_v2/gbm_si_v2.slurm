#!/bin/bash
#SBATCH --job-name=GBM_SI_v2
#SBATCH --partition=genacc_q
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/si_v2_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/si_v2_%j.err
# GSE185269 SI with v2: three arms under the identical v2 tied readout, depth, attenuation. No retraining.
set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"; BASE="$REV/results/gse185269"
S="$REV/scripts/sensitivity_gse185269/arms_v2"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
PYSC=/gpfs/home/pb25e/.conda/envs/commot/bin/python
CALLER="$REV/v2_model/auto_call_tumor_clusters_unsup_v2_tied.py"
ARGS_FROM_META="$REV/scripts/sensitivity_gse185269/arms/autocall_args_from_meta.py"
EVAL="$REV/scripts/sensitivity_gse185269/arms/eval_dna.py"
V2META="$BASE/deepmalignant_v2/seed_42/run.autocall2_tied.meta.json"
ANN="$REV/data/orthogonal_validation/GSE185269/original_geo/GSE185269_scONEseq_GBM_sample_annotation.csv.gz"
TAG=autocall2_tied; ARMS="$BASE/arms_v2"
cd "$ROOT"; export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for f in "$CALLER" "$ARGS_FROM_META" "$EVAL" "$V2META" "$ANN"; do test -s "$f" || { echo "missing $f"; exit 1; }; done
mkdir -p "$ARMS/eval"

# call <replacement for 'deepmalignant_v2/seed_42/run'>  -- runs the v2 tied caller with the seed-42 run's exact arguments
call() {
  local new="$1" pfx="$BASE/$1"
  if [[ -s "$pfx.$TAG.per_cell.tsv" ]]; then echo "already called: $new"; return; fi
  ARGS=$("$PYBIN" "$ARGS_FROM_META" "$V2META" "deepmalignant_v2/seed_42/run" "$new")
  eval "\"$PYBIN\" -u \"$CALLER\" $ARGS"
}
evaluate() { "$PYBIN" "$EVAL" --prefix "$BASE/$1.$TAG" --annotation "$ANN" --arm "$2" --seed "$3" --out_tsv "$ARMS/eval/$2_s$3.tsv"; }

echo "=== 1. joint (v2) seeds 42-46"
for s in 42 43 44 45 46; do call "deepmalignant_v2/seed_$s/run"; evaluate "deepmalignant_v2/seed_$s/run" joint "$s"; done

echo "=== 2. expression-only: re-call existing labels/latents with the tied caller"
for s in 42 43 44 45 46; do
  for ext in cells.txt labels.tsv latent.tsv; do cp -n "$BASE/deepmalignant/arm_expronly_s$s.$ext" "$ARMS/arm_expronly_s$s.$ext"; done
  call "arms_v2/arm_expronly_s$s"; evaluate "arms_v2/arm_expronly_s$s" expronly "$s"
done

echo "=== 3. CNA-only clusterings, then the same caller"
"$PYSC" -u "$S/01_cna_only_clusters_v2.py"
for m in var002 allbins; do for s in 42 43 44 45 46; do
  call "arms_v2/arm_cnaonly_${m}_s$s"; evaluate "arms_v2/arm_cnaonly_${m}_s$s" "cnaonly_$m" "$s"
done; done

echo "=== 4. aggregate";            "$PYBIN" -u "$S/03_aggregate_v2.py"
echo "=== 5. depth + diagnostics";  "$PYBIN" -u "$S/04_depth_and_diagnostics_v2.py"
echo "=== 6. attenuation";          "$PYBIN" -u "$S/05_signal_attenuation_v2.py"
echo "=== DONE $(date)"
