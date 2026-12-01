#!/bin/bash
set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scmalignant/bin/python

BASE=/gpfs/research/fangroup/pb25e/malignant/datasets/olalekan_2021/splits_olalekan2021
RNA=$BASE/rna
CELLS_CSV_DIR=$BASE/cells_csv

GENES_GLOBAL=/gpfs/research/fangroup/pb25e/malignant/datasets/olalekan_2021/Data_Olalekan2021_Ovarian/Genes.txt

mkdir -p data_h5ad/olalekan2021 predictions/olalekan2021 metrics logs

for SAMPLE in omentum2834 omentum3233 omentum3401 omentum4806 omentum5150 omentum6885
do
  echo "=== Processing Olalekan sample_${SAMPLE} ==="

  MTX=$RNA/Exp.sample_${SAMPLE}.mtx
  CELLS_ORDER=$RNA/Exp.sample_${SAMPLE}.cells_order.txt
  CELLS_CSV=$CELLS_CSV_DIR/Cells.sample_${SAMPLE}.csv

  if [[ ! -f "$MTX" ]]; then
    echo "ERROR: missing MTX: $MTX"
    exit 1
  fi
  if [[ ! -f "$CELLS_ORDER" ]]; then
    echo "ERROR: missing cells_order: $CELLS_ORDER"
    exit 1
  fi
  if [[ ! -f "$CELLS_CSV" ]]; then
    echo "ERROR: missing Cells.csv: $CELLS_CSV"
    exit 1
  fi
  if [[ ! -f "$GENES_GLOBAL" ]]; then
    echo "ERROR: missing Genes.txt: $GENES_GLOBAL"
    exit 1
  fi

  OUT_RAW=data_h5ad/olalekan2021/sample_${SAMPLE}_raw.h5ad
  OUT_PRED=predictions/olalekan2021/sample_${SAMPLE}_scMF.h5ad
  OUT_MET=metrics/olalekan2021_sample_${SAMPLE}.ALLCELLS.txt

  echo "MTX        : $MTX"
  echo "GENES      : $GENES_GLOBAL"
  echo "CELLS_ORDER: $CELLS_ORDER"
  echo "CELLS_CSV  : $CELLS_CSV"

  $PYBIN make_h5ad_cli.py \
    --mtx "$MTX" \
    --genes "$GENES_GLOBAL" \
    --cells_csv "$CELLS_CSV" \
    --cell_col cell_name \
    --cells_txt "$CELLS_ORDER" \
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
    > "$OUT_MET"

  echo "Wrote: $OUT_RAW"
  echo "Wrote: $OUT_PRED"
  echo "Wrote: $OUT_MET"
done

echo "All Olalekan samples done."