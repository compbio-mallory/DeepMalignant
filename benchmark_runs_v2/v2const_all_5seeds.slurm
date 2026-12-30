#!/bin/bash
#SBATCH --job-name=v2const_all_5seeds
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-99

# DeepMalignant v2, CONSTANT edge weights A=1 (alpha = A * beta, true weight tying, train-only dropout)
# 33 benchmark samples x 5 seeds (42-46). Rows come from scripts/v2_all/manifest.tsv.

set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
V2=gr_revision1/v2_model
MANIFEST=gr_revision1/scripts/v2_all/manifest.tsv
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=1

SEEDS=(42 43 44 45 46)
ROW=$(( SLURM_ARRAY_TASK_ID / 5 ))
SEED=${SEEDS[$(( SLURM_ARRAY_TASK_ID % 5 ))]}
LINE=$(tail -n +2 "$MANIFEST" | sed -n "$((ROW + 1))p")
test -n "$LINE"
IFS=$'\t' read -r DS SID INPUT_NPZ CELLS_SAMPLE CNA_SAMPLE <<< "$LINE"
MINREF=500; [[ "$DS" == "qian2020" ]] && MINREF=800   # Qian used 800 in the original runs

TAG=autocall2_centerNone_v1
OUTDIR=gr_revision1/results/v2const_all/${DS}/${SID}/seed_${SEED}
mkdir -p "$OUTDIR"
PFX=${OUTDIR}/run

echo "=== v2: $DS $SID seed=$SEED host=$(hostname) start=$(date)"
test -s "$INPUT_NPZ"; test -s "$CELLS_SAMPLE"; test -s "$CNA_SAMPLE"
CONST_NPZ=${OUTDIR}/inputs_const.npz
"$PYBIN" -c "import numpy as np,sys; d=dict(np.load(sys.argv[1],allow_pickle=True)); d[\"edge_weight\"]=np.ones_like(d[\"edge_weight\"]); np.savez_compressed(sys.argv[2],**d)" "$INPUT_NPZ" "$CONST_NPZ"
INPUT_NPZ=$CONST_NPZ
(cd "$V2" && "$PYBIN" -c "import gat_conv, models; print('gat_conv:', gat_conv.__file__); print('models:', models.__file__)")

"$PYBIN" "$V2/train_rna_seeded.py" \
  --npz "$INPUT_NPZ" --hidden1 64 --hidden2 16 --epochs 1000 --lr 1e-3 \
  --clusterer leiden --latent_knn 30 --resolution 2.0 \
  --lambda_contrast 0.25 --temperature 0.1 --n_neg 256 --zscore_features \
  --seed "$SEED" --out_prefix "$PFX"

"$PYBIN" auto_call_tumor_clusters_unsup_v2.py \
  --cna_csv "$CNA_SAMPLE" --names_txt "${PFX}.cells.txt" --labels_tsv "${PFX}.labels.tsv" \
  --latent_tsv "${PFX}.latent.tsv" --out_prefix "$PFX" --allow_missing_cna \
  --center_mode none --cna_burden_mode mean_abs --cluster_stat median --log1p_cna \
  --tumor_posterior_thr 0.5 --auto_refine --also_refine_big_normals --topk_big_normals 1 \
  --min_cluster_size_refine "$MINREF" --max_refine_clusters 3 --ambig_delta 0.12 \
  --k_auto --k_min 2 --k_max 10 --seed "$SEED" --tag "$TAG"

"$PYBIN" eval_unsup_tumor_clusters.py \
  --cells_csv "$CELLS_SAMPLE" --names_txt "${PFX}.cells.txt" \
  --labels_tsv "${PFX}.${TAG}.labels.tsv" --tumor_clusters_txt "${PFX}.${TAG}.tumor_clusters.txt" \
  --out_prefix "${PFX}.${TAG}"

SUMMARY="${PFX}.${TAG}.unsup_cluster_tumor_eval.summary.txt"
test -s "$SUMMARY"
echo "=== COMPLETED: $DS $SID seed=$SEED"; cat "$SUMMARY"; echo "End: $(date)"
