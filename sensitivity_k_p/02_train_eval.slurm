#!/bin/bash
#SBATCH --job-name=sens_kp_gao
#SBATCH --output=gr_revision1/logs/sensitivity_k_p_gao/%x_%A_%a.out
#SBATCH --error=gr_revision1/logs/sensitivity_k_p_gao/%x_%A_%a.err
#SBATCH --partition=genacc_q
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --array=0-99%20

# 4 samples x 5 k x 5 p = 100 tasks; each task runs seeds 42, 43, 44 in sequence.
# Implementation, dropout and all other settings copied from
# r3q5_aneuploid_lift/scripts/10_gao_tnbc_legacy_5seeds.slurm; only the input graph changes.

set -euo pipefail
cd /gpfs/research/fangroup/pb25e/malignant

IMPL=gr_revision1/r3q5_aneuploid_lift/legacy_attention
DROPOUT=0.0
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python

export PYTHONPATH="$PWD/$IMPL:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=8

SAMPLES=(DCIS1 TNBC1 TNBC2 TNBC3)
KS=(5 10 20 30 50)
PS=(1 2 4 6 8)
SEEDS=(42 43 44)

i=$SLURM_ARRAY_TASK_ID
SID=${SAMPLES[$((i % 4))]};  i=$((i / 4))
K=${KS[$((i % 5))]};         i=$((i / 5))
P=${PS[$((i % 5))]}

SPLITS=datasets/gao_et_al_2021/splits_gao2021
CELLS_CSV="$SPLITS/cells_csv/Cells.sample_${SID}.csv"
CNA_CSV="$SPLITS/cna/CNA.sample_${SID}.csv"
INPUT_NPZ=gr_revision1/results/sensitivity_k_p_gao/graphs/${SID}/k${K}_p${P}.npz
TAG=sens_kp_legacy

for FILE in "$INPUT_NPZ" "$CELLS_CSV" "$CNA_CSV" "$IMPL/train_rna_seeded.py" "$IMPL/models.py" "$IMPL/gat_conv.py"; do
    test -s "$FILE" || { echo "ERROR: Missing $FILE"; exit 1; }
done

echo "=== Gao k x p sensitivity: $SID k=$K p=$P | impl=$IMPL dropout=$DROPOUT | $(hostname) $(date) ==="

for SEED in "${SEEDS[@]}"; do
    OUTDIR=gr_revision1/results/sensitivity_k_p_gao/runs/${SID}/k${K}_p${P}/seed_${SEED}
    PFX="$OUTDIR/run"
    SUMMARY="${PFX}.${TAG}.unsup_cluster_tumor_eval.summary.txt"

    if [[ -s "$SUMMARY" ]]; then
        echo "[skip] seed $SEED already done"; continue
    fi
    mkdir -p "$OUTDIR"
    sha256sum "$IMPL"/*.py > "$OUTDIR/source_hashes.txt"
    echo "--- seed $SEED  $(date)"

    # Step 1: train
    "$PYBIN" "$IMPL/train_rna_seeded.py" \
        --npz "$INPUT_NPZ" \
        --hidden1 64 \
        --hidden2 16 \
        --heads 1 \
        --dropout "$DROPOUT" \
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

    # Step 2: unsupervised malignant calling
    "$PYBIN" auto_call_tumor_clusters_unsup_v2.py \
        --cna_csv "$CNA_CSV" \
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
        --tag "$TAG"

    # Step 3: evaluate
    "$PYBIN" eval_unsup_tumor_clusters.py \
        --cells_csv "$CELLS_CSV" \
        --names_txt "${PFX}.cells.txt" \
        --labels_tsv "${PFX}.${TAG}.labels.tsv" \
        --tumor_clusters_txt "${PFX}.${TAG}.tumor_clusters.txt" \
        --out_prefix "${PFX}.${TAG}"

    test -s "$SUMMARY"
    cat "$SUMMARY"
done

echo "=== COMPLETED: $SID k=$K p=$P  $(date) ==="
