#!/bin/bash
set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scmalignant/bin/python

BASE=/gpfs/research/fangroup/pb25e/malignant/datasets/qian_et_al_2020/splits_qian2020
RNA=$BASE/rna
CELLS_CSV_DIR=$BASE/cells_csv
CELL_LIST_DIR=$BASE/cell_lists

GENES_GLOBAL=/gpfs/research/fangroup/pb25e/malignant/datasets/qian_et_al_2020/Data_Qian2020_Breast/Genes.txt

mkdir -p data_h5ad/qian2020 predictions/qian2020 metrics logs

for SAMPLE in 42 43 47 49 51 53 54
do
  echo "=== Processing Qian sample_${SAMPLE} ==="

  MTX=$RNA/Exp_data_UMIcounts.sample_${SAMPLE}.mtx
  CELLS_CSV=$CELLS_CSV_DIR/Cells.sample_${SAMPLE}.csv
  CELL_TXT=$CELL_LIST_DIR/sample_${SAMPLE}.cells.txt

  if [[ ! -f "$MTX" ]]; then
    echo "ERROR: missing MTX: $MTX"
    exit 1
  fi
  if [[ ! -f "$CELLS_CSV" ]]; then
    echo "ERROR: missing Cells.csv: $CELLS_CSV"
    exit 1
  fi
  if [[ ! -f "$CELL_TXT" ]]; then
    echo "ERROR: missing full cell list: $CELL_TXT"
    exit 1
  fi
  if [[ ! -f "$GENES_GLOBAL" ]]; then
    echo "ERROR: missing Genes.txt: $GENES_GLOBAL"
    exit 1
  fi

  OUT_RAW=data_h5ad/qian2020/sample_${SAMPLE}_raw.h5ad
  OUT_PRED=predictions/qian2020/sample_${SAMPLE}_scMF.h5ad
  OUT_MET_ALL=metrics/qian2020_sample_${SAMPLE}.ALLCELLS.txt

  echo "MTX      : $MTX"
  echo "GENES    : $GENES_GLOBAL"
  echo "CELLS_CSV: $CELLS_CSV"
  echo "CELL_TXT : $CELL_TXT"

  # Build h5ad using the FULL RNA cell list (matches MTX columns)
  # Metadata join from Cells.csv is still applied; missing rows become NaN.
  $PYBIN make_h5ad_cli.py \
    --mtx "$MTX" \
    --genes "$GENES_GLOBAL" \
    --cells_csv "$CELLS_CSV" \
    --cell_col cell_name \
    --cells_txt "$CELL_TXT" \
    --out_h5ad "$OUT_RAW"

  $PYBIN run_scmf_cli.py \
    --h5ad "$OUT_RAW" \
    --resources_dir resources \
    --feature_path resources/combined_tumor_up_down_degs.txt \
    --out_h5ad "$OUT_PRED" \
    --method LogisticRegression \
    --norm \
    --threads 4

  $PYBIN qc_compare_cli.py \
    --h5ad "$OUT_PRED" \
    --show_crosstab \
    > "$OUT_MET_ALL"

  echo "Wrote: $OUT_RAW"
  echo "Wrote: $OUT_PRED"
  echo "Wrote: $OUT_MET_ALL"
done

echo "All Qian samples done."