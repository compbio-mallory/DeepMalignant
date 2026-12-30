#!/bin/bash
#SBATCH --job-name=v2_visium_seed42
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/dcis_rerun/%x_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/dcis_rerun/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-15

# DeepMalignant v2 (alpha = A * beta, true weight tying, train-only dropout) on the 8 revision Visium
# sections; tasks 0-7 = CNA-weighted edges, 8-15 = constant edges A=1. Seed 42, v2 benchmark settings.
set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant
REV=$ROOT/gr_revision1
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
V2=gr_revision1/v2_model
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=1

SECTIONS=(crc_sn048_a121573_rep1 crc_sn048_a121573_rep2 crc_sn048_a416371_rep1 crc_sn048_a416371_rep2
          crc_sn123_a595688_rep1 crc_sn123_a938797_rep1_x tls_kc3 tls_lc2)
SEC=${SECTIONS[$(( SLURM_ARRAY_TASK_ID % 8 ))]}
VARIANT=$([[ $SLURM_ARRAY_TASK_ID -lt 8 ]] && echo v2 || echo v2const)
SEED=42
TAG=autocall2_centerNone_v1

B=$REV/results/visium_r3q6/$SEC
INPUT_NPZ=$B/graphs/${SEC}_CNAedge_k20_p4.npz
CNA_SAMPLE=$B/graph_inputs/CNA.csv
OUTDIR=$REV/results/visium_v2/$VARIANT/$SEC/seed_${SEED}
mkdir -p "$OUTDIR"
PFX=$OUTDIR/run

echo "=== $VARIANT $SEC seed=$SEED host=$(hostname) start=$(date)"
test -s "$INPUT_NPZ"; test -s "$CNA_SAMPLE"
if [[ $VARIANT == v2const ]]; then
  CONST_NPZ=$OUTDIR/inputs_const.npz
  "$PYBIN" -c "import numpy as np,sys; d=dict(np.load(sys.argv[1],allow_pickle=True)); d[\"edge_weight\"]=np.ones_like(d[\"edge_weight\"]); np.savez_compressed(sys.argv[2],**d)" "$INPUT_NPZ" "$CONST_NPZ"
  INPUT_NPZ=$CONST_NPZ
fi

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
  --min_cluster_size_refine 500 --max_refine_clusters 3 --ambig_delta 0.12 \
  --k_auto --k_min 2 --k_max 10 --seed "$SEED" --tag "$TAG"

test -s "${PFX}.${TAG}.tumor_clusters.txt"
echo "tumor clusters: $(tr '\n' ' ' < ${PFX}.${TAG}.tumor_clusters.txt)"
echo "=== COMPLETED: $VARIANT $SEC end=$(date)"
