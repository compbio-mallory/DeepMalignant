#!/usr/bin/env bash
set -euo pipefail

sid="${1:?usage: run_sample.sh <sample_id>}"
QIAN_ROOT="/gpfs/research/fangroup/pb25e/malignant/datasets/qian_et_al_2020"
QIAN_SPLITS="${QIAN_ROOT}/splits_qian2020"

CELLS="${QIAN_SPLITS}/cell_lists/sample_${sid}.cells.txt"
CELLS_CSV="${QIAN_SPLITS}/cells_csv/Cells.sample_${sid}.csv"
CNA="${QIAN_SPLITS}/cna/CNA.sample_${sid}.csv"
RNA_DIR="${QIAN_SPLITS}/rna/sample_${sid}"
OUT_DIR="${QIAN_SPLITS}/out/sample_${sid}"
LOG_DIR="${QIAN_SPLITS}/logs"

mkdir -p "$RNA_DIR" "$OUT_DIR" "$LOG_DIR"

echo "[INFO] sample=$sid"
echo "[INFO] CELLS=$CELLS"
echo "[INFO] CELLS_CSV=$CELLS_CSV"
echo "[INFO] CNA=$CNA"
echo "[INFO] RNA_DIR=$RNA_DIR"
echo "[INFO] OUT_DIR=$OUT_DIR"

# quick sanity checks
test -s "$CELLS"
test -s "$CELLS_CSV"
test -s "$CNA"

# optional: ensure CNA rows match cell list count
n_cells=$(wc -l < "$CELLS")
n_cna_rows=$(($(wc -l < "$CNA")-1))
if [[ "$n_cells" -ne "$n_cna_rows" ]]; then
  echo "[ERROR] cell_list rows ($n_cells) != CNA rows ($n_cna_rows) for sample $sid" >&2
  exit 2
fi

###############################################################################
# TODO: plug in your existing pipeline commands here
# Keep inputs/outputs per-sample inside $OUT_DIR.
#
# Example placeholders (replace with your real scripts):
#
# 1) Make per-sample h5ad (if your pipeline does this)
# python make_h5ad.py --cells_csv "$CELLS_CSV" --cna_csv "$CNA" --rna_dir "$RNA_DIR" --out "$OUT_DIR/sample_${sid}.h5ad"
#
# 2) Run model/inference
# python run_model.py --h5ad "$OUT_DIR/sample_${sid}.h5ad" --out "$OUT_DIR/pred.csv"
#
# 3) Evaluate
# python qc_compare_cli.py --h5ad "$OUT_DIR/sample_${sid}.h5ad" --pred "$OUT_DIR/pred.csv" --out "$OUT_DIR/metrics.txt"
###############################################################################

echo "[DONE] sample $sid"
