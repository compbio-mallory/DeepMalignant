#!/bin/bash
#SBATCH --job-name=moncada_ablation5
#SBATCH --output=gr_revision1/logs/%x_%A_%a.out
#SBATCH --error=gr_revision1/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=genacc_q
#SBATCH --array=0-23%4

set -euo pipefail

cd /gpfs/research/fangroup/pb25e/malignant

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

VARIANTS=(const_weight expr_only feature_drop)
SAMPLES=(PDAC_A PDAC_B)
SEEDS=(43 44 45 46)

# 3 variants x 2 samples x 4 seeds
VARIANT=${VARIANTS[$((SLURM_ARRAY_TASK_ID % 3))]}
SID=${SAMPLES[$(((SLURM_ARRAY_TASK_ID / 3) % 2))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 6))]}

SPLITS=datasets/moncada_et_al_2020/splits_moncada2020

CELLS_SAMPLE="${SPLITS}/cells_csv/Cells.sample_${SID}.csv"
CNA_SAMPLE="${SPLITS}/cna/CNA.sample_${SID}.csv"

case "$VARIANT" in
    const_weight)
        INPUT_NPZ="results/const_edge_weight/moncada2020/per_sample/sample_${SID}/inputs.npz"
        CALL_TAG=const1_leiden_k30_res2
        TRAIN_SCRIPT=gr_revision1/train_rna_seeded.py
        ;;
    expr_only)
        INPUT_NPZ="results/ablation_expronly/moncada2020/per_sample/sample_${SID}/inputs.npz"
        CALL_TAG=expronly_leiden_k30_res2
        TRAIN_SCRIPT=gr_revision1/train_rna_expronly_seeded.py
        ;;
    feature_drop)
        INPUT_NPZ="results/ablation_feature_drop_topcorr/moncada2020/per_sample/sample_${SID}/inputs.npz"
        CALL_TAG=featdrop_topcorr_union_leiden_k30_res2
        TRAIN_SCRIPT=gr_revision1/train_rna_seeded.py
        ;;
esac

OUTDIR="gr_revision1/results/moncada2020_5seeds/${VARIANT}/${SID}/seed_${SEED}"
mkdir -p "$OUTDIR"

PFX="${OUTDIR}/run"

echo "====================================="
echo "Variant: $VARIANT"
echo "Sample: $SID"
echo "Seed: $SEED"
echo "Input: $INPUT_NPZ"
echo "Trainer: $TRAIN_SCRIPT"
echo "Output: $OUTDIR"
echo "Host: $(hostname)"
echo "Start: $(date)"
echo "====================================="

test -s "$INPUT_NPZ"
test -s "$TRAIN_SCRIPT"
test -s "$CELLS_SAMPLE"
test -s "$CNA_SAMPLE"

# Step 1: Model training
if [[ "$VARIANT" == "expr_only" ]]; then

    "$PYBIN" "$TRAIN_SCRIPT" \
        --npz "$INPUT_NPZ" \
        --hidden1 64 \
        --hidden2 16 \
        --epochs 1000 \
        --lr 1e-3 \
        --clusterer leiden \
        --latent_knn 30 \
        --resolution 2.0 \
        --zscore_features \
        --seed "$SEED" \
        --out_prefix "$PFX"

else

    "$PYBIN" "$TRAIN_SCRIPT" \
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
        --out_prefix "$PFX"

fi

# Step 2: Unsupervised tumor calling
"$PYBIN" auto_call_tumor_clusters_unsup_v2.py \
    --cna_csv "$CNA_SAMPLE" \
    --names_txt "${PFX}.cells.txt" \
    --labels_tsv "${PFX}.labels.tsv" \
    --latent_tsv "${PFX}.latent.tsv" \
    --out_prefix "$PFX" \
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
    --tag "$CALL_TAG"

# Step 3: Evaluation
"$PYBIN" eval_unsup_tumor_clusters.py \
    --cells_csv "$CELLS_SAMPLE" \
    --names_txt "${PFX}.cells.txt" \
    --labels_tsv "${PFX}.${CALL_TAG}.labels.tsv" \
    --tumor_clusters_txt "${PFX}.${CALL_TAG}.tumor_clusters.txt" \
    --out_prefix "${PFX}.${CALL_TAG}"

SUMMARY="${PFX}.${CALL_TAG}.unsup_cluster_tumor_eval.summary.txt"
test -s "$SUMMARY"

echo "====================================="
echo "COMPLETED: $VARIANT $SID seed=$SEED"
cat "$SUMMARY"
echo "End: $(date)"
