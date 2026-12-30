#!/bin/bash
#SBATCH --job-name=ht_v2_gao
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-27

# Hyperparameter tuning (SI Section 1, Fig. S2) with DeepMalignant v2 + tied GMM caller.
# 7 configurations x 4 Gao samples = 28 tasks; each task runs seeds 42-46 in sequence.
# One variable changed at a time from the default (hidden 64/16, 1 head, lr 1e-3, dropout 0.4).
# Finished seeds are skipped, so the same command can be resubmitted.

set -uo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
V2=gr_revision1/v2_model
MANIFEST=gr_revision1/scripts/v2_all/manifest.tsv
CALLER=$V2/auto_call_tumor_clusters_unsup_v2_tied.py
TAG=autocall2_tied
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=1

#        name     hidden1 hidden2 heads lr
CONFIGS=("base    64 16 1 1e-3"
         "heads2  64 16 2 1e-3"
         "heads4  64 16 4 1e-3"
         "lat32   64 32 1 1e-3"
         "lat8    64 8  1 1e-3"
         "lr1e-4  64 16 1 1e-4"
         "lr1e-2  64 16 1 1e-2")
SAMPLES=(DCIS1 TNBC1 TNBC2 TNBC3)
SEEDS=(42 43 44 45 46)

i=$SLURM_ARRAY_TASK_ID
SID=${SAMPLES[$((i % 4))]}
read -r CFG H1 H2 HEADS LR <<< "${CONFIGS[$((i / 4))]}"

LINE=$(awk -F'\t' -v s="$SID" '$1=="gao2021" && $2==s' "$MANIFEST")
IFS=$'\t' read -r DS _ INPUT_NPZ CELLS_SAMPLE CNA_SAMPLE <<< "$LINE"
test -s "$INPUT_NPZ" && test -s "$CELLS_SAMPLE" && test -s "$CNA_SAMPLE" || { echo "missing inputs for $SID"; exit 1; }

echo "=== HT v2: cfg=$CFG ($H1/$H2 heads=$HEADS lr=$LR) sample=$SID host=$(hostname) start=$(date)"
NFAIL=0
for SEED in "${SEEDS[@]}"; do
  OUTDIR=gr_revision1/results/ht_v2/gao2021/${CFG}/${SID}/seed_${SEED}
  PFX=$OUTDIR/run
  DONE=${PFX}.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv
  if [[ -s "$DONE" ]]; then echo "[SKIP] seed $SEED"; continue; fi
  mkdir -p "$OUTDIR"
  echo "--- seed $SEED $(date +%T)"
  "$PYBIN" "$V2/train_rna_seeded.py" \
    --npz "$INPUT_NPZ" --hidden1 "$H1" --hidden2 "$H2" --heads "$HEADS" --epochs 1000 --lr "$LR" \
    --clusterer leiden --latent_knn 30 --resolution 2.0 \
    --lambda_contrast 0.25 --temperature 0.1 --n_neg 256 --zscore_features \
    --seed "$SEED" --out_prefix "$PFX" \
  && "$PYBIN" "$CALLER" \
    --cna_csv "$CNA_SAMPLE" --names_txt "${PFX}.cells.txt" --labels_tsv "${PFX}.labels.tsv" \
    --latent_tsv "${PFX}.latent.tsv" --out_prefix "$PFX" --allow_missing_cna \
    --center_mode none --cna_burden_mode mean_abs --cluster_stat median --log1p_cna \
    --tumor_posterior_thr 0.5 --auto_refine --also_refine_big_normals --topk_big_normals 1 \
    --min_cluster_size_refine 500 --max_refine_clusters 3 --ambig_delta 0.12 \
    --k_auto --k_min 2 --k_max 10 --seed "$SEED" --tag "$TAG" \
  && "$PYBIN" eval_unsup_tumor_clusters.py \
    --cells_csv "$CELLS_SAMPLE" --names_txt "${PFX}.cells.txt" \
    --labels_tsv "${PFX}.${TAG}.labels.tsv" --tumor_clusters_txt "${PFX}.${TAG}.tumor_clusters.txt" \
    --out_prefix "${PFX}.${TAG}" \
  && [[ -s "$DONE" ]] && echo "[DONE] seed $SEED" \
  || { echo "[FAIL] cfg=$CFG $SID seed $SEED" >&2; NFAIL=$((NFAIL + 1)); }
done
echo "=== finished: $NFAIL failed. End: $(date)"
[[ $NFAIL -eq 0 ]]
