#!/bin/bash
#SBATCH --job-name=GBM_v2_eval
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --partition=genacc_q
#SBATCH --array=0-4
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/v2_eval_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/v2_eval_%A_%a.err

# Tumor calling with the ORIGINAL run's stored settings (only GMM -> tied, seed -> this run), then DNA evaluation.
set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
CALLER="$REV/v2_model/auto_call_tumor_clusters_unsup_v2_tied.py"
TAG=autocall2_tied
ORIG_META="$REV/results/gse185269/deepmalignant/run_public_var002.autocall2_centerNone_v1.meta.json"
SEEDS=(42 43 44 45 46); SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
PFX="$REV/results/gse185269/deepmalignant_v2/seed_${SEED}/run"
for e in cells.txt labels.tsv latent.tsv; do test -s "${PFX}.${e}"; done
test -s "$ORIG_META"

# Rebuild the original calling arguments (CNA file and all flags) from the stored meta
mapfile -t CALL_ARGS < <("$PYBIN" - "$ORIG_META" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])); a = m.get("args", m)
skip = {"names_txt", "labels_tsv", "latent_tsv", "out_prefix", "tag", "seed"}
for k, v in a.items():
    if k in skip or v is None or v is False:
        continue
    print(f"--{k}")
    if v is not True:
        print(v)
PY
)
echo "calling args from original run: ${CALL_ARGS[*]}"
"$PYBIN" -u "$CALLER" "${CALL_ARGS[@]}" --names_txt "${PFX}.cells.txt" --labels_tsv "${PFX}.labels.tsv" \
  --latent_tsv "${PFX}.latent.tsv" --out_prefix "$PFX" --seed "$SEED" --tag "$TAG"

"$PYBIN" -u "$REV/scripts/gse185269/evaluate_dna_v2.py" --prefix "$PFX" --tag "$TAG" \
  --outdir "$REV/results/gse185269/evaluation_v2/seed_${SEED}"
