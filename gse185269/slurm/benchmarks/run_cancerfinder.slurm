#!/bin/bash
#SBATCH --job-name=GBM_CancerF
#SBATCH --partition=genacc_q
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/benchmarks/cancerfinder_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/benchmarks/cancerfinder_%j.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REPO="$ROOT/benchmark/SequencingCancerFinder"
BASE="$ROOT/gr_revision1/results/gse185269"
OUT="$BASE/benchmarks/cancerfinder"

PYBIN=/gpfs/home/pb25e/.conda/envs/scf/bin/python
CKP="$REPO/checkpoints/sc_pretrain_article.pkl"
RAW="$BASE/benchmarks/scmalignantfinder/GSE185269_raw.h5ad"
PRED="$OUT/GSE185269_cancerfinder_thr0.5.csv"

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=8
export PYTHONUNBUFFERED=1

test -s "$RAW"
test -s "$CKP"
test -x "$PYBIN"

mkdir -p "$OUT"

# Create unique temporary directory on the compute node.
SCRATCH=$(mktemp -d /tmp/gse185269_cancerfinder_XXXXXX)
trap 'rm -rf -- "$SCRATCH"' EXIT

TFILE="$SCRATCH/GSE185269_raw_T.h5ad"

echo "=== CANCERFINDER GSE185269 ==="
echo "Host: $(hostname)"
echo "Job: ${SLURM_JOB_ID}"
echo "Start: $(date)"
echo "Scratch: $SCRATCH"

cd "$REPO"

echo "=== TRANSPOSE RNA MATRIX ==="

"$PYBIN" -u scripts/transpose_h5ad.py \
  "$RAW" "$TFILE"

echo "=== VERIFY TRANSPOSED MATRIX ==="

"$PYBIN" - "$RAW" "$TFILE" <<'PY'
import sys
import anndata as ad

original, transposed = sys.argv[1:]

a = ad.read_h5ad(original, backed="r")
b = ad.read_h5ad(transposed, backed="r")

print("Original:", a.shape)
print("Transposed:", b.shape)

assert a.shape == (1210, 50098)
assert b.shape == (50098, 1210)
assert list(a.obs_names) == list(b.var_names)
assert list(a.var_names) == list(b.obs_names)

print("TRANSPOSE VERIFICATION PASSED")
PY

echo "=== RUN CANCERFINDER ==="

# Avoid overwriting any existing predictions.
test ! -e "$PRED"

"$PYBIN" -u infer.py \
  --ckp "$CKP" \
  --matrix "$TFILE" \
  --out "$PRED" \
  --threshold 0.5

echo "=== VERIFY PREDICTIONS ==="

"$PYBIN" - "$PRED" "$RAW" <<'PY'
import sys
import pandas as pd
import anndata as ad

pred_path, raw_path = sys.argv[1:]

p = pd.read_csv(pred_path)
a = ad.read_h5ad(raw_path, backed="r")

assert {"sample", "predict"}.issubset(p.columns)
assert len(p) == a.n_obs == 1210
assert p["sample"].is_unique
assert set(p["sample"].astype(str)) == set(a.obs_names.astype(str))
assert p["predict"].notna().all()
assert set(p["predict"].unique()).issubset({0, 1})

print("Cells:", len(p))
print("Prediction counts:")
print(p["predict"].value_counts(dropna=False))
print("CANCERFINDER VERIFICATION PASSED")
PY

echo "=== CANCERFINDER FINISHED ==="
echo "End: $(date)"
