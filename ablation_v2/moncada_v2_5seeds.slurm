#!/bin/bash
#SBATCH --job-name=moncada_v2_5seeds
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-9%4

# DeepMalignant v2 (revised CNA-modulated attention + true weight tying), Moncada PDAC_A/PDAC_B, seeds 42-46.
# Same inputs, hyperparameters, tumor calling and evaluation as moncada2020_5seeds.slurm;
# only the model code differs (gr_revision1/v2_model/{gat_conv,models}.py).

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
cd "$ROOT"

V2=gr_revision1/v2_model          # contains ONLY gat_conv.py, models.py, train_rna_seeded.py
# The trainer lives in $V2, so Python puts $V2 first on sys.path and imports the new
# gat_conv/models from there; everything else (utils, etc.) still resolves from $ROOT.
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=8
export TF_NUM_INTEROP_THREADS=1

AUTO_TAG=autocall2_centerNone_v1

# 2 samples x 5 seeds
SAMPLES=(PDAC_A PDAC_B)
SEEDS=(42 43 44 45 46)

SID=${SAMPLES[$((SLURM_ARRAY_TASK_ID % 2))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 2))]}

SPLITS=datasets/moncada_et_al_2020/splits_moncada2020
CELLS_SAMPLE=${SPLITS}/cells_csv/Cells.sample_${SID}.csv
CNA_SAMPLE=${SPLITS}/cna/CNA.sample_${SID}.csv

# Same graph inputs as the original runs (edge construction is unchanged)
INPUT_NPZ=results/autocall2_locked_v1/moncada2020/inputs/${SID}.npz

OUTDIR=gr_revision1/results/moncada2020_v2/${SID}/seed_${SEED}
mkdir -p "$OUTDIR"
OUT_PREFIX=${OUTDIR}/run

echo "=== DeepMalignant v2 five-seed run ==="
echo "Sample: $SID  Seed: $SEED  Host: $(hostname)  Start: $(date)"
echo "Input: $INPUT_NPZ"
echo "Output: $OUTDIR"

test -s "$INPUT_NPZ"
test -s "$CELLS_SAMPLE"
test -s "$CNA_SAMPLE"
test -s "$V2/gat_conv.py"
test -s "$V2/models.py"
test -s "$V2/train_rna_seeded.py"

# Record which model code was actually imported (must point into $V2)
cd "$V2"
"$PYBIN" -c "import gat_conv, models; print('gat_conv:', gat_conv.__file__); print('models:', models.__file__)"
cd "$ROOT"

# Step 1: Training (new model code)
$PYBIN "$V2/train_rna_seeded.py" \
  --npz "$INPUT_NPZ" \
  --hidden1 64 \
  --hidden2 16 \
  --epochs 1000 \
  --lr 1e-3 \
  --clusterer leiden \
  --latent_knn 30 \
  --resolution 2.0 \
  --lambda_contrast 0.25 \
  --temperature 0.1 \
  --n_neg 256 \
  --zscore_features \
  --seed "$SEED" \
  --out_prefix "$OUT_PREFIX"

# Step 2: Unsupervised tumor calling (unchanged)
$PYBIN auto_call_tumor_clusters_unsup_v2.py \
  --cna_csv "$CNA_SAMPLE" \
  --names_txt "${OUT_PREFIX}.cells.txt" \
  --labels_tsv "${OUT_PREFIX}.labels.tsv" \
  --latent_tsv "${OUT_PREFIX}.latent.tsv" \
  --out_prefix "$OUT_PREFIX" \
  --allow_missing_cna \
  --center_mode none \
  --cna_burden_mode mean_abs \
  --cluster_stat median \
  --log1p_cna \
  --tumor_posterior_thr 0.5 \
  --auto_refine \
  --also_refine_big_normals \
  --topk_big_normals 1 \
  --min_cluster_size_refine 500 \
  --max_refine_clusters 3 \
  --ambig_delta 0.12 \
  --k_auto --k_min 2 --k_max 10 \
  --seed "$SEED" \
  --tag "$AUTO_TAG"

# Step 3: Evaluation (unchanged)
$PYBIN eval_unsup_tumor_clusters.py \
  --cells_csv "$CELLS_SAMPLE" \
  --names_txt "${OUT_PREFIX}.cells.txt" \
  --labels_tsv "${OUT_PREFIX}.${AUTO_TAG}.labels.tsv" \
  --tumor_clusters_txt "${OUT_PREFIX}.${AUTO_TAG}.tumor_clusters.txt" \
  --out_prefix "${OUT_PREFIX}.${AUTO_TAG}"

SUMMARY="${OUT_PREFIX}.${AUTO_TAG}.unsup_cluster_tumor_eval.summary.txt"
test -s "$SUMMARY"
echo "=== COMPLETED: $SID seed=$SEED ==="
cat "$SUMMARY"
echo "End: $(date)"
