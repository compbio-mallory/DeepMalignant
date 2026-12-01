#!/bin/bash
#SBATCH --job-name=crc_rna_bench
#SBATCH --partition=genacc_q
#SBATCH --array=0-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/visium_r3q6/crc_annotated/rna_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/visium_r3q6/crc_annotated/rna_%A_%a.err

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
SAMPLE="${SAMPLE:?set SAMPLE}"

BASE="$REV/results/visium_r3q6/$SAMPLE"
INPUT="$BASE/graph_inputs"

SCMF="$ROOT/scmalignantFinder"
SCF="$ROOT/benchmark/SequencingCancerFinder"

SCMF_PY=/gpfs/home/pb25e/.conda/envs/scmalignant/bin/python
SCF_PY=/gpfs/home/pb25e/.conda/envs/scf/bin/python
R=/gpfs/home/pb25e/.conda/envs/precancell_r/bin/Rscript

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export R_LIBS_USER="$HOME/R/precancell_visium"

echo "Task=$SLURM_ARRAY_TASK_ID"
echo "Node=$(hostname)"
echo "Start=$(date)"

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then

    OUT="$BASE/benchmarks/scmalignantfinder"
    mkdir -p "$OUT"

    "$SCMF_PY" "$SCMF/make_h5ad_cli.py" \
      --mtx "$INPUT/GeneExpression.mtx.gz" \
      --genes "$INPUT/Genes.txt" \
      --cells_csv "$INPUT/Cells.csv" \
      --cell_col cell_name \
      --out_h5ad "$OUT/raw.h5ad"

    "$SCMF_PY" -u "$SCMF/run_scmf_cli.py" \
      --h5ad "$OUT/raw.h5ad" \
      --resources_dir "$SCMF/resources" \
      --feature_path "$SCMF/resources/combined_tumor_up_down_degs.txt" \
      --out_h5ad "$OUT/predictions.h5ad" \
      --method LogisticRegression \
      --norm \
      --threads 8

elif [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then

    OUT="$BASE/benchmarks/cancerfinder"
    mkdir -p "$OUT"

    "$SCMF_PY" "$SCMF/make_h5ad_cli.py" \
      --mtx "$INPUT/GeneExpression.mtx.gz" \
      --genes "$INPUT/Genes.txt" \
      --cells_csv "$INPUT/Cells.csv" \
      --cell_col cell_name \
      --out_h5ad "$OUT/raw.h5ad"

    cd "$SCF"

    "$SCF_PY" scripts/transpose_h5ad.py \
      "$OUT/raw.h5ad" "$OUT/raw_T.h5ad"

    "$SCF_PY" -u infer.py \
      --ckp "$SCF/checkpoints/sc_pretrain_article.pkl" \
      --matrix "$OUT/raw_T.h5ad" \
      --out "$OUT/predictions.csv" \
      --threshold 0.5

elif [ "$SLURM_ARRAY_TASK_ID" -eq 2 ]; then

    "$R" --vanilla \
      "$REV/scripts/visium_r3q6/tls_panel/panel_run_precancell.R" \
      "$SAMPLE"

else
    echo "Invalid array index"
    exit 1
fi

echo "COMPLETED: task=$SLURM_ARRAY_TASK_ID"
echo "End=$(date)"
