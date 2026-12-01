#!/bin/bash
#SBATCH --job-name=qian_pathway
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=genacc_q
#SBATCH --array=0-62

set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
MASTER_SIG=/gpfs/research/fangroup/pb25e/malignant/signatures/master_signature_genes_unique.txt
SIG_DIR=/gpfs/research/fangroup/pb25e/malignant/signatures
RESULTS_ROOT=/gpfs/research/fangroup/pb25e/malignant/results/pathway_perturbation/qian2020
FULL_ROOT=/gpfs/research/fangroup/pb25e/malignant/results/autocall2_locked_v1/qian2020/runs

DATA_DIR=/gpfs/research/fangroup/pb25e/malignant/datasets/qian_et_al_2020
GENES_TXT=${DATA_DIR}/Data_Qian2020_Breast/Genes.txt
CELLS_ALL=${DATA_DIR}/Data_Qian2020_Breast/Cells.csv
MTX_ALL=${DATA_DIR}/Data_Qian2020_Breast/Exp_data_UMIcounts.mtx
SPLITS=${DATA_DIR}/splits_qian2020

CENTER_MODE=per_segment_median
CALL_TAG=pathwayPerturb_leiden_k30_res2
COMPARE_TAG=autocall2_locked_v1

mkdir -p logs "${RESULTS_ROOT}"

SAMPLES=(42 43 47 49 51 53 54)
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
CNA_SAMPLE=${SPLITS}/cna/CNA.sample_${SID}.csv
CELLS_CSV_SAMPLE=${SPLITS}/cells_csv/Cells.sample_${SID}.csv
MTX_SAMPLE=${SPLITS}/rna/Exp.sample_${SID}.mtx
CELL_ORDER_TXT=${SPLITS}/rna/Exp.sample_${SID}.cells_order.txt

RUN_TAG=qian2020_RNAfeat_CNAedge_leiden_${COMPARE_TAG}_sample_${SID}
BASELINE_DIR=${FULL_ROOT}/${RUN_TAG}
BASELINE_LABELS=${BASELINE_DIR}/${RUN_TAG}.labels.tsv

OUTDIR=${RESULTS_ROOT}/sample_${SID}/${PNAME}
mkdir -p "${OUTDIR}"

REDUCED_SIG=${OUTDIR}/signatures_minus_pathway.txt
PATHWAY_META=${OUTDIR}/pathway_meta.json
INPUT_NPZ=${OUTDIR}/inputs.npz
OUT_PREFIX=${OUTDIR}/run

echo "=== Qian pathway perturbation ==="
echo "SID=${SID}"
echo "PATHWAY=${PNAME}"
echo "OUTDIR=${OUTDIR}"
echo "BASELINE_LABELS=${BASELINE_LABELS}"
echo "START=$(date)"
echo "================================"

[[ -s "${GENES_TXT}" ]] || { echo "FATAL missing ${GENES_TXT}"; exit 2; }
[[ -s "${CELL_LIST}" ]] || { echo "FATAL missing ${CELL_LIST}"; exit 2; }
[[ -s "${CNA_SAMPLE}" ]] || { echo "FATAL missing ${CNA_SAMPLE}"; exit 2; }
[[ -s "${CELLS_CSV_SAMPLE}" ]] || { echo "FATAL missing ${CELLS_CSV_SAMPLE}"; exit 2; }
[[ -s "${MTX_ALL}" ]] || { echo "FATAL missing ${MTX_ALL}"; exit 2; }
[[ -s "${CELLS_ALL}" ]] || { echo "FATAL missing ${CELLS_ALL}"; exit 2; }
[[ -s "${BASELINE_LABELS}" ]] || { echo "FATAL missing baseline labels: ${BASELINE_LABELS}"; exit 2; }

if [[ ! -s "${MTX_SAMPLE}" ]] || [[ ! -s "${CELL_ORDER_TXT}" ]]; then
  ${PYBIN} /gpfs/research/fangroup/pb25e/malignant/subset_mtx_by_cells.py \
    --mtx "${MTX_ALL}" \
    --cells_csv_all "${CELLS_ALL}" \
    --cell_list "${CELL_LIST}" \
    --out_mtx "${MTX_SAMPLE}" \
    --out_cell_order_txt "${CELL_ORDER_TXT}"
fi

${PYBIN} /gpfs/research/fangroup/pb25e/malignant/make_reduced_sig_from_pathway.py \
  --master_sig "${MASTER_SIG}" \
  --pathway_genes "${SIG_DIR}/${PFILE}" \
  --out_sig "${REDUCED_SIG}" \
  --out_meta "${PATHWAY_META}" \
  --pathway_name "${PNAME}"

${PYBIN} /gpfs/research/fangroup/pb25e/malignant/build_graph_inputs_v4_cnaedge_rawcos.py \
  --cna_csv "${CNA_SAMPLE}" \
  --cells_csv "${CELLS_CSV_SAMPLE}" \
  --genes_txt "${GENES_TXT}" \
  --mtx "${MTX_SAMPLE}" \
  --sig_genes_txt "${REDUCED_SIG}" \
  --k 20 \
  --power 4.0 \
  --allow_missing_cna \
  --out "${INPUT_NPZ}"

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
  --min_cluster_size_refine 800 \
  --max_refine_clusters 3 \
  --ambig_delta 0.12 \
  --k_auto --k_min 2 --k_max 10 \
  --tag "${CALL_TAG}"

${PYBIN} /gpfs/research/fangroup/pb25e/malignant/score_pathway_perturbation_ari.py \
  --baseline_labels "${BASELINE_LABELS}" \
  --perturbed_labels "${OUT_PREFIX}.labels.tsv" \
  --pathway_meta "${PATHWAY_META}" \
  --pathway_name "${PNAME}" \
  --alpha 0.5 \
  --out_json "${OUTDIR}/score_alpha0.5.json"

echo "=== DONE $(date) ==="