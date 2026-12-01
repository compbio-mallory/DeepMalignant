#!/bin/bash
set -euo pipefail

PYBIN=/gpfs/home/pb25e/.conda/envs/scmalignant/bin/python

BASE=/gpfs/research/fangroup/pb25e/malignant/datasets/lee_et_al_2020/splits_lee2020
RNA=$BASE/rna
CELLS_CSV_DIR=$BASE/cells_csv
CELL_LIST_DIR=$BASE/cell_lists

GENES_GLOBAL=/gpfs/research/fangroup/pb25e/malignant/datasets/lee_et_al_2020/Data_Lee2020_Colorectal/Genes.txt

mkdir -p data_h5ad/lee2020 predictions/lee2020 metrics logs

for SAMPLE in SMC01 SMC02 SMC04 SMC07 SMC08 SMC09 SMC11 SMC14 SMC15 SMC16 SMC18 SMC20 SMC21 SMC23
do
  echo "=== Processing Lee sample_${SAMPLE} ==="

  MTX=$RNA/Exp.sample_${SAMPLE}.mtx
  CELLS_CSV=$CELLS_CSV_DIR/Cells.sample_${SAMPLE}.csv
  CELL_TXT=$CELL_LIST_DIR/sample_${SAMPLE}.cells.txt
  CELLS_ORDER=$RNA/Exp.sample_${SAMPLE}.cells_order.txt

  if [[ ! -f "$MTX" ]]; then
    echo "ERROR: missing MTX: $MTX"
    exit 1
  fi
  if [[ ! -f "$CELLS_CSV" ]]; then
    echo "ERROR: missing Cells.csv: $CELLS_CSV"
    exit 1
  fi
  if [[ ! -f "$CELL_TXT" ]]; then
    echo "ERROR: missing cell list: $CELL_TXT"
    exit 1
  fi
  if [[ ! -f "$GENES_GLOBAL" ]]; then
    echo "ERROR: missing Genes.txt: $GENES_GLOBAL"
    exit 1
  fi

  # Read MTX dims: first non-comment line
  MTX_DIMS=$(awk '!/^%/ {print; exit}' "$MTX")
  MTX_COLS=$(echo "$MTX_DIMS" | awk '{print $2}')

  N_CELLTXT=$(wc -l < "$CELL_TXT")
  N_CSV=$(expr $(wc -l < "$CELLS_CSV") - 1)

  if [[ -f "$CELLS_ORDER" ]]; then
    N_ORDER=$(wc -l < "$CELLS_ORDER")
  else
    N_ORDER=0
  fi

  # Choose the cell-name source that matches MTX cols
  if [[ "$MTX_COLS" -eq "$N_ORDER" && "$N_ORDER" -gt 0 ]]; then
    CHOSEN_CELLS="$CELLS_ORDER"
    CHOSEN_LABEL="cells_order"
  elif [[ "$MTX_COLS" -eq "$N_CELLTXT" ]]; then
    CHOSEN_CELLS="$CELL_TXT"
    CHOSEN_LABEL="cells.txt"
  elif [[ "$MTX_COLS" -eq "$N_CSV" ]]; then
    CHOSEN_CELLS=""
    CHOSEN_LABEL="Cells.csv"
  else
    echo "ERROR: no matching cell source for $SAMPLE"
    echo "  MTX cols    = $MTX_COLS"
    echo "  cells_order = $N_ORDER"
    echo "  cells.txt   = $N_CELLTXT"
    echo "  Cells.csv   = $N_CSV"
    exit 1
  fi

  OUT_RAW=data_h5ad/lee2020/sample_${SAMPLE}_raw.h5ad
  OUT_PRED=predictions/lee2020/sample_${SAMPLE}_scMF.h5ad
  OUT_MET=metrics/lee2020_sample_${SAMPLE}.ALLCELLS.txt

  echo "MTX         : $MTX"
  echo "MTX dims    : $MTX_DIMS"
  echo "GENES       : $GENES_GLOBAL"
  echo "CELLS_CSV   : $CELLS_CSV"
  echo "CELL SOURCE : $CHOSEN_LABEL"

  if [[ "$CHOSEN_LABEL" == "Cells.csv" ]]; then
    $PYBIN make_h5ad_cli.py \
      --mtx "$MTX" \
      --genes "$GENES_GLOBAL" \
      --cells_csv "$CELLS_CSV" \
      --cell_col cell_name \
      --out_h5ad "$OUT_RAW"
  else
    $PYBIN make_h5ad_cli.py \
      --mtx "$MTX" \
      --genes "$GENES_GLOBAL" \
      --cells_csv "$CELLS_CSV" \
      --cell_col cell_name \
      --cells_txt "$CHOSEN_CELLS" \
      --out_h5ad "$OUT_RAW"
  fi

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

echo "All Lee samples done."