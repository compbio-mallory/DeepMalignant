#!/bin/bash
set -euo pipefail

EVAL="/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/scripts/eval_precancell.py"

echo -e "dataset\tsample\tprecision\trecall\tf1\taccuracy\tTP\tFP\tFN\tTN"

# Gao
GAO_CELLS_DIR="/gpfs/research/fangroup/pb25e/malignant/datasets/gao_et_al_2021/splits_gao2021/cells_csv"
GAO_PRED_DIR="/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/results/gao2021"
for s in DCIS1 TNBC1 TNBC2 TNBC3; do
  pred="${GAO_PRED_DIR}/${s}.precancell.tsv"
  cells="${GAO_CELLS_DIR}/Cells.sample_${s}.csv"
  out=$(python "$EVAL" --pred "$pred" --cells "$cells" --id-col cell_name --truth-col cell_type | tail -n 6)
  # parse from evaluator output
  prec=$(echo "$out" | grep -E "^Precision" | awk '{print $2}')
  rec=$(echo "$out" | grep -E "^Recall"    | awk '{print $2}')
  f1=$(echo "$out"  | grep -E "^F1"        | awk '{print $2}')
  acc=$(echo "$out" | grep -E "^Accuracy"  | awk '{print $2}')
  conf=$(echo "$out"| grep -E "^TP=")
  TP=$(echo "$conf" | sed -n 's/.*TP=\([0-9]*\).*/\1/p')
  FP=$(echo "$conf" | sed -n 's/.*FP=\([0-9]*\).*/\1/p')
  FN=$(echo "$conf" | sed -n 's/.*FN=\([0-9]*\).*/\1/p')
  TN=$(echo "$conf" | sed -n 's/.*TN=\([0-9]*\).*/\1/p')
  echo -e "gao2021\t${s}\t${prec}\t${rec}\t${f1}\t${acc}\t${TP}\t${FP}\t${FN}\t${TN}"
done

# Qian
QIAN_CELLS_DIR="/gpfs/research/fangroup/pb25e/malignant/datasets/qian_et_al_2020/splits_qian2020/cells_csv"
QIAN_PRED_DIR="/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/results/qian2020"
for s in 42 43 47 49 51 53 54; do
  pred="${QIAN_PRED_DIR}/sample_${s}.precancell.tsv"
  cells="${QIAN_CELLS_DIR}/Cells.sample_${s}.csv"
  out=$(python "$EVAL" --pred "$pred" --cells "$cells" --id-col cell_name --truth-col cell_type | tail -n 6)
  prec=$(echo "$out" | grep -E "^Precision" | awk '{print $2}')
  rec=$(echo "$out" | grep -E "^Recall"    | awk '{print $2}')
  f1=$(echo "$out"  | grep -E "^F1"        | awk '{print $2}')
  acc=$(echo "$out" | grep -E "^Accuracy"  | awk '{print $2}')
  conf=$(echo "$out"| grep -E "^TP=")
  TP=$(echo "$conf" | sed -n 's/.*TP=\([0-9]*\).*/\1/p')
  FP=$(echo "$conf" | sed -n 's/.*FP=\([0-9]*\).*/\1/p')
  FN=$(echo "$conf" | sed -n 's/.*FN=\([0-9]*\).*/\1/p')
  TN=$(echo "$conf" | sed -n 's/.*TN=\([0-9]*\).*/\1/p')
  echo -e "qian2020\tsample_${s}\t${prec}\t${rec}\t${f1}\t${acc}\t${TP}\t${FP}\t${FN}\t${TN}"
done
