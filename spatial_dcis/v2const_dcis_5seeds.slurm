#!/bin/bash
#SBATCH --job-name=v2const_dcis_5seeds
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/dcis_rerun/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/dcis_rerun/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-9

# DeepMalignant v2, CONSTANT edge weights A=1 (alpha = A * beta, true weight tying, train-only dropout) on DCIS1/DCIS2 Visium.
# Same settings as v2_all_5seeds.slurm; graphs = original paper DCIS inputs.npz. No eval (no ground truth).
set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
REV=$ROOT/gr_revision1
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
V2=gr_revision1/v2_model
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=1

SAMPLES=(DCIS1 DCIS2)
SEEDS=(42 43 44 45 46)
SID=${SAMPLES[$(( SLURM_ARRAY_TASK_ID / 5 ))]}
SEED=${SEEDS[$(( SLURM_ARRAY_TASK_ID % 5 ))]}
RESOLUTION=${RESOLUTION:-2.0}
TAG=autocall2_centerNone_v1

INPUT_NPZ=$REV/data/dcis/$SID/inputs.npz
CNA_SAMPLE=$REV/data/dcis/$SID/CNA.sample_${SID}.csv
OUTDIR=$REV/results/dcis_rerun/v2const/$SID/seed_${SEED}
mkdir -p "$OUTDIR"
PFX=$OUTDIR/run
CONST_NPZ=$OUTDIR/inputs_const.npz
"$PYBIN" -c "import numpy as np,sys; d=dict(np.load(sys.argv[1],allow_pickle=True)); d[\"edge_weight\"]=np.ones_like(d[\"edge_weight\"]); np.savez_compressed(sys.argv[2],**d)" "$INPUT_NPZ" "$CONST_NPZ"
INPUT_NPZ=$CONST_NPZ

echo "=== v2 DCIS: $SID seed=$SEED res=$RESOLUTION host=$(hostname) start=$(date)"
test -s "$INPUT_NPZ"; test -s "$CNA_SAMPLE"
(cd "$V2" && "$PYBIN" -c "import gat_conv, models; print('gat_conv:', gat_conv.__file__); print('models:', models.__file__)")

"$PYBIN" "$V2/train_rna_seeded.py" \
  --npz "$INPUT_NPZ" --hidden1 64 --hidden2 16 --epochs 1000 --lr 1e-3 \
  --clusterer leiden --latent_knn 30 --resolution "$RESOLUTION" \
  --lambda_contrast 0.25 --temperature 0.1 --n_neg 256 --zscore_features \
  --seed "$SEED" --out_prefix "$PFX"

"$PYBIN" auto_call_tumor_clusters_unsup_v2.py \
  --cna_csv "$CNA_SAMPLE" --names_txt "${PFX}.cells.txt" --labels_tsv "${PFX}.labels.tsv" \
  --latent_tsv "${PFX}.latent.tsv" --out_prefix "$PFX" --allow_missing_cna \
  --center_mode none --cna_burden_mode mean_abs --cluster_stat median --log1p_cna \
  --tumor_posterior_thr 0.5 --auto_refine --also_refine_big_normals --topk_big_normals 1 \
  --min_cluster_size_refine 500 --max_refine_clusters 3 --ambig_delta 0.12 \
  --k_auto --k_min 2 --k_max 10 --seed "$SEED" --tag "$TAG"

test -s "${PFX}.${TAG}.tumor_clusters.txt"
echo "tumor clusters: $(tr '\n' ' ' < ${PFX}.${TAG}.tumor_clusters.txt)"
echo "=== COMPLETED: $SID seed=$SEED end=$(date)"
