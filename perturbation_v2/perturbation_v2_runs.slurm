#!/bin/bash
#SBATCH --job-name=perturb_v2
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-99

# Pathway perturbation + null model, DeepMalignant v2 + tied GMM caller.
# Each array task runs a contiguous chunk of rows of run_manifest.tsv.
# Model seed fixed at 42 (main benchmark run); null draws differ only in which genes are removed.
# Finished rows are skipped, so the same command can be resubmitted to fill gaps.

set -uo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
V2=gr_revision1/v2_model
PV2=gr_revision1/scripts/perturbation_v2
MANIFEST=gr_revision1/results/perturbation_v2/run_manifest.tsv
MASTER_SIG=signatures/master_signature_genes_unique.txt
CALLER=$V2/auto_call_tumor_clusters_unsup_v2_tied.py
TAG=autocall2_tied
SEED=42
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=1

NROWS=$(( $(wc -l < "$MANIFEST") - 1 ))
NTASKS=100   # fixed, so resubmitting single task ids keeps the same chunks
CHUNK=$(( (NROWS + NTASKS - 1) / NTASKS ))
START=$(( SLURM_ARRAY_TASK_ID * CHUNK ))
END=$(( START + CHUNK - 1 )); (( END >= NROWS )) && END=$(( NROWS - 1 ))
echo "=== task ${SLURM_ARRAY_TASK_ID}: rows ${START}-${END} of ${NROWS} host=$(hostname) start=$(date)"

run_row () {
  local kind=$1 ds=$2 sid=$3 pw=$4 draw=$5 gseed=$6 k=$7 pfile=$8 npz=$9
  local bgenes=${10} cells=${11} cna=${12} minref=${13} od=${14}
  local PFX=$od/run
  local DONE=${PFX}.${TAG}.unsup_cluster_tumor_eval.per_cell.tsv
  if [[ -s "$DONE" ]]; then echo "[SKIP] $od"; return 0; fi
  mkdir -p "$od"
  if [[ "$kind" == "pathway" ]]; then
    PARGS=(--pathway_file "$pfile")
  else
    PARGS=(--k "$k" --gene_seed "$gseed")
  fi
  "$PYBIN" "$PV2/make_pert_input_v2.py" --base_npz "$npz" --base_genes "$bgenes" \
    --master_sig "$MASTER_SIG" "${PARGS[@]}" \
    --out_npz "$od/inputs.npz" --out_meta "$od/perturb_meta.json" || return 1
  "$PYBIN" "$V2/train_rna_seeded.py" \
    --npz "$od/inputs.npz" --hidden1 64 --hidden2 16 --epochs 1000 --lr 1e-3 \
    --clusterer leiden --latent_knn 30 --resolution 2.0 \
    --lambda_contrast 0.25 --temperature 0.1 --n_neg 256 --zscore_features \
    --seed "$SEED" --out_prefix "$PFX" || return 1
  "$PYBIN" "$CALLER" \
    --cna_csv "$cna" --names_txt "${PFX}.cells.txt" --labels_tsv "${PFX}.labels.tsv" \
    --latent_tsv "${PFX}.latent.tsv" --out_prefix "$PFX" --allow_missing_cna \
    --center_mode none --cna_burden_mode mean_abs --cluster_stat median --log1p_cna \
    --tumor_posterior_thr 0.5 --auto_refine --also_refine_big_normals --topk_big_normals 1 \
    --min_cluster_size_refine "$minref" --max_refine_clusters 3 --ambig_delta 0.12 \
    --k_auto --k_min 2 --k_max 10 --seed "$SEED" --tag "$TAG" || return 1
  "$PYBIN" eval_unsup_tumor_clusters.py \
    --cells_csv "$cells" --names_txt "${PFX}.cells.txt" \
    --labels_tsv "${PFX}.${TAG}.labels.tsv" --tumor_clusters_txt "${PFX}.${TAG}.tumor_clusters.txt" \
    --out_prefix "${PFX}.${TAG}" || return 1
  [[ -s "$DONE" ]] || return 1
  rm -f "$od/inputs.npz"       # rebuildable in seconds; saves disk
  echo "[DONE] $kind $ds $sid $pw draw=$draw"
}

NFAIL=0
for (( i=START; i<=END; i++ )); do
  LINE=$(sed -n "$(( i + 2 ))p" "$MANIFEST")
  IFS=$'\t' read -r -a F <<< "$LINE"
  echo "--- row $i: ${F[0]} ${F[1]} ${F[2]} ${F[3]} draw=${F[4]}  $(date +%T)"
  if ! run_row "${F[@]}"; then echo "[FAIL] row $i: $LINE" >&2; NFAIL=$((NFAIL + 1)); fi
done
echo "=== task ${SLURM_ARRAY_TASK_ID} finished: ${NFAIL} failed rows. End: $(date)"
[[ $NFAIL -eq 0 ]]
