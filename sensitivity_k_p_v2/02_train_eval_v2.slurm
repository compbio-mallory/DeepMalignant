#!/bin/bash
#SBATCH --job-name=kp_gao_v2
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.err
#SBATCH --partition=genacc_q
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-99

# k x p sensitivity (SI Table S1), DeepMalignant v2 + tied GMM caller.
# 4 Gao samples x 5 k x 5 p = 100 tasks; each task runs seeds 42-44 in sequence.
# Reuses the verified graphs in results/sensitivity_k_p_gao/graphs (k20_p4 == benchmark input).
# Finished seeds are skipped, so the same command can be resubmitted.

set -uo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
V2=gr_revision1/v2_model
CALLER=$V2/auto_call_tumor_clusters_unsup_v2_tied.py
TAG=autocall2_tied
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=1

SAMPLES=(DCIS1 TNBC1 TNBC2 TNBC3)
KS=(5 10 20 30 50)
PS=(1 2 4 6 8)
SEEDS=(42 43 44)

i=$SLURM_ARRAY_TASK_ID
SID=${SAMPLES[$((i % 4))]};  i=$((i / 4))
K=${KS[$((i % 5))]};         i=$((i / 5))
P=${PS[$((i % 5))]}

SPLITS=datasets/gao_et_al_2021/splits_gao2021
CELLS_CSV=$SPLITS/cells_csv/Cells.sample_${SID}.csv
CNA_CSV=$SPLITS/cna/CNA.sample_${SID}.csv
INPUT_NPZ=gr_revision1/results/sensitivity_k_p_gao/graphs/${SID}/k${K}_p${P}.npz
for F in "$INPUT_NPZ" "$CELLS_CSV" "$CNA_CSV"; do test -s "$F" || { echo "missing $F"; exit 1; }; done

echo "=== k x p v2: $SID k=$K p=$P host=$(hostname) start=$(date)"
NFAIL=0
for SEED in "${SEEDS[@]}"; do
  OUTDIR=gr_revision1/results/sensitivity_k_p_gao_v2/runs/${SID}/k${K}_p${P}/seed_${SEED}
  PFX=$OUTDIR/run
  DONE=${PFX}.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv
  if [[ -s "$DONE" ]]; then echo "[SKIP] seed $SEED"; continue; fi
  mkdir -p "$OUTDIR"
  echo "--- seed $SEED $(date +%T)"
  "$PYBIN" "$V2/train_rna_seeded.py" \
    --npz "$INPUT_NPZ" --hidden1 64 --hidden2 16 --epochs 1000 --lr 1e-3 \
    --clusterer leiden --latent_knn 30 --resolution 2.0 \
    --lambda_contrast 0.25 --temperature 0.1 --n_neg 256 --zscore_features \
    --seed "$SEED" --out_prefix "$PFX" \
  && "$PYBIN" "$CALLER" \
    --cna_csv "$CNA_CSV" --names_txt "${PFX}.cells.txt" --labels_tsv "${PFX}.labels.tsv" \
    --latent_tsv "${PFX}.latent.tsv" --out_prefix "$PFX" --allow_missing_cna \
    --center_mode none --cna_burden_mode mean_abs --cluster_stat median --log1p_cna \
    --tumor_posterior_thr 0.5 --auto_refine --also_refine_big_normals --topk_big_normals 1 \
    --min_cluster_size_refine 500 --max_refine_clusters 3 --ambig_delta 0.12 \
    --k_auto --k_min 2 --k_max 10 --seed "$SEED" --tag "$TAG" \
  && "$PYBIN" eval_unsup_tumor_clusters.py \
    --cells_csv "$CELLS_CSV" --names_txt "${PFX}.cells.txt" \
    --labels_tsv "${PFX}.${TAG}.labels.tsv" --tumor_clusters_txt "${PFX}.${TAG}.tumor_clusters.txt" \
    --out_prefix "${PFX}.${TAG}" \
  && [[ -s "$DONE" ]] && echo "[DONE] seed $SEED" \
  || { echo "[FAIL] $SID k=$K p=$P seed $SEED" >&2; NFAIL=$((NFAIL + 1)); }
done
echo "=== finished: $NFAIL failed. End: $(date)"
[[ $NFAIL -eq 0 ]]
