#!/bin/bash
#SBATCH --job-name=v2_featdrop_moncada
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-9

# Feature ablation for DeepMalignant v2 on Moncada: remove the union of the top-20 genes most
# correlated with each latent dimension of the v2 full model (seed 42), retrain v2 (5 seeds), tied GMM.
set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
V2=gr_revision1/v2_model
CALLER=$V2/auto_call_tumor_clusters_unsup_v2_tied.py
TAG=autocall2_tied
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=1

SAMPLES=(PDAC_A PDAC_B); SEEDS=(42 43 44 45 46)
SID=${SAMPLES[$((SLURM_ARRAY_TASK_ID % 2))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 2))]}

DATA_DIR=datasets/moncada_et_al_2020
GENES_TXT=${DATA_DIR}/Data_Moncada2020_Pancreas/Genes.txt
MASTER_SIG=signatures/master_signature_genes_unique.txt
SPLITS=${DATA_DIR}/splits_moncada2020
CELL_LIST=${SPLITS}/cell_lists/sample_${SID}.cells.cna_intersection.txt
CELLS_CSV_SAMPLE=${SPLITS}/cells_csv/Cells.sample_${SID}.csv
CNA_SAMPLE=${SPLITS}/cna/CNA.sample_${SID}.csv
MTX_SAMPLE=${SPLITS}/rna/Exp.sample_${SID}.mtx

FULL_NPZ=results/autocall2_locked_v1/moncada2020/inputs/${SID}.npz
FULL=gr_revision1/results/v2_all/moncada2020/${SID}/seed_42/run          # v2 full model, seed 42
OUTDIR=gr_revision1/results/v2_featdrop/moncada2020/${SID}/seed_${SEED}
PREP=${OUTDIR}/prep
PFX=${OUTDIR}/run
mkdir -p "$PREP"

echo "=== v2 feature ablation: $SID seed=$SEED host=$(hostname) start=$(date)"
for f in "$FULL_NPZ" "${FULL}.latent.tsv" "${FULL}.cells.txt" "$GENES_TXT" "$MASTER_SIG" \
         "$CELL_LIST" "$CELLS_CSV_SAMPLE" "$CNA_SAMPLE" "$MTX_SAMPLE"; do test -s "$f" || { echo "[FATAL] missing $f"; exit 2; }; done

# 1) top-20 genes per latent dimension of the v2 full model -> union
$PYBIN attribution_union_from_fullmodel.py --npz "$FULL_NPZ" --latent_tsv "${FULL}.latent.tsv" \
  --cells_txt "${FULL}.cells.txt" --genes_txt "$GENES_TXT" --sig_genes_txt "$MASTER_SIG" --top_k 20 --outdir "$PREP"
test -s "$PREP/top20_union_genes.txt"
echo "[INFO] union genes removed: $(wc -l < "$PREP/top20_union_genes.txt")"

# 2) reduced signature + intersected cells + graph inputs
$PYBIN make_reduced_sig_from_union.py --master_sig "$MASTER_SIG" --remove_genes "$PREP/top20_union_genes.txt" \
  --out_sig "$PREP/signatures_minus_top20_union.txt"
CELLS_INT=${PREP}/Cells.sample_${SID}.cna_intersection.csv
awk -F, -v list="$CELL_LIST" 'BEGIN{while((getline x < list)>0) want[x]=1; close(list)} NR==1{print; next} ($1 in want){print}' \
  "$CELLS_CSV_SAMPLE" > "$CELLS_INT"
$PYBIN build_graph_inputs_v4_cnaedge_rawcos.py --cna_csv "$CNA_SAMPLE" --cells_csv "$CELLS_INT" --genes_txt "$GENES_TXT" \
  --mtx "$MTX_SAMPLE" --sig_genes_txt "$PREP/signatures_minus_top20_union.txt" --k 20 --power 4.0 \
  --out "${OUTDIR}/inputs.npz" --allow_missing_cna

# 3) train v2, tied-GMM tumor calling, evaluation
$PYBIN "$V2/train_rna_seeded.py" --npz "${OUTDIR}/inputs.npz" --hidden1 64 --hidden2 16 --epochs 1000 --lr 1e-3 \
  --clusterer leiden --latent_knn 30 --resolution 2.0 --lambda_contrast 0.25 --temperature 0.1 --n_neg 256 \
  --zscore_features --seed "$SEED" --out_prefix "$PFX"
$PYBIN "$CALLER" --cna_csv "$CNA_SAMPLE" --names_txt "${PFX}.cells.txt" --labels_tsv "${PFX}.labels.tsv" \
  --latent_tsv "${PFX}.latent.tsv" --out_prefix "$PFX" --allow_missing_cna --center_mode none \
  --cna_burden_mode mean_abs --cluster_stat median --log1p_cna --tumor_posterior_thr 0.5 --auto_refine \
  --also_refine_big_normals --topk_big_normals 1 --min_cluster_size_refine 500 --max_refine_clusters 3 \
  --ambig_delta 0.12 --k_auto --k_min 2 --k_max 10 --seed "$SEED" --tag "$TAG"
$PYBIN eval_unsup_tumor_clusters.py --cells_csv "$CELLS_CSV_SAMPLE" --names_txt "${PFX}.cells.txt" \
  --labels_tsv "${PFX}.${TAG}.labels.tsv" --tumor_clusters_txt "${PFX}.${TAG}.tumor_clusters.txt" --out_prefix "${PFX}.${TAG}"
echo "=== COMPLETED $SID seed=$SEED: $(grep -o 'precision=.*' ${PFX}.${TAG}.unsup_cluster_tumor_eval.summary.txt)"
