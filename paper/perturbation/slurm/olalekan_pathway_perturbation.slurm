#!/bin/bash
#SBATCH --job-name=olalekan_pathway
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-53

set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
MASTER_SIG=/gpfs/research/fangroup/pb25e/malignant/signatures/master_signature_genes_unique.txt
SIG_DIR=/gpfs/research/fangroup/pb25e/malignant/signatures
RESULTS_ROOT=/gpfs/research/fangroup/pb25e/malignant/results/pathway_perturbation/olalekan2021
FULL_ROOT=/gpfs/research/fangroup/pb25e/malignant/results/autocall2_locked_v1/olalekan2021/per_sample

DATA_DIR=/gpfs/research/fangroup/pb25e/malignant/datasets/olalekan_2021
GENES_TXT=${DATA_DIR}/Data_Olalekan2021_Ovarian/Genes.txt
SPLITS=${DATA_DIR}/splits_olalekan2021
CENTER_MODE=none
CALL_TAG=pathwayPerturb_leiden_k30_res2

mkdir -p logs "${RESULTS_ROOT}"

mapfile -t SAMPLES < "${SPLITS}/logs/samples.txt"
PATHWAYS=(
  Cell_Cycle.txt
  DNA_damage.txt
  DNA_repair.txt
  Invasion.txt
  evading_growth_supressors.txt
  enabling_replicative_immortality.txt
  genome_instability_and_mutation.txt
  resisting_cell_death
  normal_enriched.txt
)

NP=${#PATHWAYS[@]}
sidx=$(( SLURM_ARRAY_TASK_ID / NP ))
pidx=$(( SLURM_ARRAY_TASK_ID % NP ))

SID=${SAMPLES[$sidx]}
PFILE=${PATHWAYS[$pidx]}
PNAME=$(basename "$PFILE")
PNAME=${PNAME%.txt}

CELL_LIST=${SPLITS}/cell_lists/sample_${SID}.cells.cna_intersection.txt
CELLS_CSV_SAMPLE=${SPLITS}/cells_csv/Cells.sample_${SID}.csv
CNA_SAMPLE=${SPLITS}/cna/CNA.sample_${SID}.csv
MTX_SAMPLE=${SPLITS}/rna/Exp.sample_${SID}.mtx

OUTDIR=${RESULTS_ROOT}/sample_${SID}/${PNAME}
mkdir -p "${OUTDIR}"

CELLS_SAMPLE_INT=${OUTDIR}/Cells.sample_${SID}.cna_intersection.csv
REDUCED_SIG=${OUTDIR}/signatures_minus_pathway.txt
PATHWAY_META=${OUTDIR}/pathway_meta.json
INPUT_NPZ=${OUTDIR}/inputs.npz
OUT_PREFIX=${OUTDIR}/run

echo "=== Olalekan pathway perturbation ==="
echo "SID=${SID}"
echo "PATHWAY=${PNAME}"
echo "OUTDIR=${OUTDIR}"
echo "START=$(date)"
echo "===================================="

awk -F, -v list="${CELL_LIST}" '
BEGIN{ while((getline x < list)>0){ want[x]=1 } close(list) }
NR==1{ print; next }
($1 in want){ print }
' "${CELLS_CSV_SAMPLE}" > "${CELLS_SAMPLE_INT}"

${PYBIN} /gpfs/research/fangroup/pb25e/malignant/make_reduced_sig_from_pathway.py \
  --master_sig "${MASTER_SIG}" \
  --pathway_genes "${SIG_DIR}/${PFILE}" \
  --out_sig "${REDUCED_SIG}" \
  --out_meta "${PATHWAY_META}" \
  --pathway_name "${PNAME}"

${PYBIN} /gpfs/research/fangroup/pb25e/malignant/build_graph_inputs_v4_cnaedge_rawcos.py \
  --cna_csv "${CNA_SAMPLE}" \
  --cells_csv "${CELLS_SAMPLE_INT}" \
  --genes_txt "${GENES_TXT}" \
  --mtx "${MTX_SAMPLE}" \
  --sig_genes_txt "${REDUCED_SIG}" \
  --k 20 \
  --power 4.0 \
  --out "${INPUT_NPZ}" \
  --allow_missing_cna

${PYBIN} /gpfs/research/fangroup/pb25e/malignant/train_rna.py \
  --npz "${INPUT_NPZ}" \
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
  --out_prefix "${OUT_PREFIX}"

${PYBIN} /gpfs/research/fangroup/pb25e/malignant/auto_call_tumor_clusters_unsup_v2.py \
  --cna_csv "${CNA_SAMPLE}" \
  --names_txt "${OUT_PREFIX}.cells.txt" \
  --labels_tsv "${OUT_PREFIX}.labels.tsv" \
  --latent_tsv "${OUT_PREFIX}.latent.tsv" \
  --out_prefix "${OUT_PREFIX}" \
  --allow_missing_cna \
  --center_mode "${CENTER_MODE}" \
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
  --tag "${CALL_TAG}"

${PYBIN} /gpfs/research/fangroup/pb25e/malignant/score_pathway_perturbation_ari.py \
  --baseline_labels "${FULL_ROOT}/sample_${SID}/run.labels.tsv" \
  --perturbed_labels "${OUT_PREFIX}.labels.tsv" \
  --pathway_meta "${PATHWAY_META}" \
  --pathway_name "${PNAME}" \
  --alpha 0.5 \
  --out_json "${OUTDIR}/score_alpha0.5.json"

echo "=== DONE $(date) ==="