#!/bin/bash
set -euo pipefail

BENCH="/gpfs/research/fangroup/pb25e/malignant/benchmark/ikarus_per_sample"
PYBIN="/gpfs/home/pb25e/.conda/envs/ikarus_bench/bin/python"
QC="/gpfs/research/fangroup/pb25e/malignant/scmalignantFinder/qc_compare_cli.py"

cd "$BENCH"

task_id="${1:?need task id (1-based line index excluding header)}"

row=$(tail -n +2 samples.tsv | sed -n "${task_id}p")
dataset=$(echo "$row" | cut -f1)
sample=$(echo "$row" | cut -f2)
h5ad=$(echo "$row" | cut -f3)

name="${dataset}_${sample}"

mkdir -p "results/${name}" logs results/assets

# Canonicalize + validate the input path
h5ad_real=$(realpath "$h5ad" 2>/dev/null || true)
echo "[INFO] dataset=$dataset sample=$sample name=$name"
echo "[INFO] h5ad(raw) =$h5ad"
echo "[INFO] h5ad(real)=$h5ad_real"
test -f "$h5ad_real" || { echo "[ERROR] missing input h5ad: $h5ad_real"; exit 2; }

# Assets (reused)
SIG="results/assets/signatures.gmt"
MODEL="results/assets/core_model.joblib"
test -s "$SIG" || { echo "[ERROR] missing $SIG"; exit 1; }
test -s "$MODEL" || { echo "[ERROR] missing $MODEL"; exit 1; }

# Run IKARUS
$PYBIN scripts/run_ikarus_predict.py \
  --h5ad "$h5ad_real" \
  --outdir "results" \
  --name "$name" \
  --signatures_gmt "$SIG" \
  --model_path "$MODEL"

pred_csv="results/${name}/${name}/prediction.csv"
out_h5ad="results/${name}/${name}_with_ikarus.h5ad"

# Attach predictions (by order)
$PYBIN scripts/attach_ikarus_to_h5ad.py \
  --h5ad_in "$h5ad_real" \
  --prediction_csv "$pred_csv" \
  --h5ad_out "$out_h5ad" \
  --pred_col final_pred \
  --out_obs_col ikarus_final_pred \
  --mode by_order

# QC metrics
metrics_txt="results/${name}/${name}.qc.txt"
$PYBIN "$QC" \
  --h5ad "$out_h5ad" \
  --truth_col cell_type \
  --pos_label Malignant \
  --pred_col ikarus_final_pred \
  --pred_pos_label Tumor \
  --show_crosstab \
  | tee "$metrics_txt"

metrics_tsv="results/${name}/${name}.metrics.tsv"
tp=$(grep -E "^TP=" "$metrics_txt" | sed -E 's/.*TP=([0-9]+).*/\1/')
fp=$(grep -E "^TP=" "$metrics_txt" | sed -E 's/.*FP=([0-9]+).*/\1/')
fn=$(grep -E "^TP=" "$metrics_txt" | sed -E 's/.*FN=([0-9]+).*/\1/')
tn=$(grep -E "^TP=" "$metrics_txt" | sed -E 's/.*TN=([0-9]+).*/\1/')
prec=$(grep -E "^Precision:" "$metrics_txt" | awk '{print $2}')
acc=$(grep -E "^Accuracy:" "$metrics_txt" | awk '{print $2}')
f1=$(grep -E "^F1:" "$metrics_txt" | awk '{print $2}')
rec=$(grep -E "^Recall:" "$metrics_txt" | awk '{print $2}')

echo -e "dataset\tsample\tname\ttp\tfp\tfn\ttn\tprecision\trecall\tf1\taccuracy" > "$metrics_tsv"
echo -e "${dataset}\t${sample}\t${name}\t${tp}\t${fp}\t${fn}\t${tn}\t${prec}\t${rec}\t${f1}\t${acc}" >> "$metrics_tsv"

echo "[INFO] wrote: $metrics_txt"
echo "[INFO] wrote: $metrics_tsv"
