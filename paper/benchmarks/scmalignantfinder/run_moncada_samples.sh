#!/bin/bash
set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scmalignant/bin/python

BASE=/gpfs/research/fangroup/pb25e/malignant/datasets/moncada_et_al_2020/splits_moncada2020
RNA=$BASE/rna
CELLS_CSV_DIR=$BASE/cells_csv

GENES_GLOBAL=/gpfs/research/fangroup/pb25e/malignant/datasets/moncada_et_al_2020/Data_Moncada2020_Pancreas/Genes.txt

mkdir -p data_h5ad/moncada2020 predictions/moncada2020 metrics logs

for SAMPLE in PDAC_A PDAC_B
do
  echo "=== Processing Moncada sample_${SAMPLE} ==="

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

  OUT_RAW=data_h5ad/moncada2020/sample_${SAMPLE}_raw.h5ad
  OUT_PRED=predictions/moncada2020/sample_${SAMPLE}_scMF.h5ad
  OUT_MET=metrics/moncada2020_sample_${SAMPLE}.ALLCELLS.txt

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

echo "All Moncada samples done."