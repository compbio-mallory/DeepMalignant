#!/bin/bash

PYBIN=/gpfs/home/pb25e/.conda/envs/scmalignant/bin/python

BASE=/gpfs/research/fangroup/pb25e/malignant/datasets/gao_et_al_2021/splits_gao2021
GENES=/gpfs/research/fangroup/pb25e/malignant/datasets/gao_et_al_2021/Data_Gao2021_Breast/Breast/Genes.txt

for SAMPLE in DCIS1 TNBC1 TNBC2 TNBC3
do
    echo "Processing $SAMPLE"

    $PYBIN make_h5ad_cli.py \
      --mtx $BASE/rna/Exp.sample_${SAMPLE}.mtx \
      --genes $GENES \
      --cells_csv $BASE/cells_csv/Cells.sample_${SAMPLE}.csv \
      --out_h5ad data_h5ad/gao2021/${SAMPLE}_raw.h5ad

    $PYBIN run_scmf_cli.py \
      --h5ad data_h5ad/gao2021/${SAMPLE}_raw.h5ad \
      --resources_dir resources \
      --feature_path resources/combined_tumor_up_down_degs.txt \
      --out_h5ad predictions/gao2021/${SAMPLE}_scMF.h5ad \
      --norm \
      --threads 4

    $PYBIN qc_compare_cli.py \
      --h5ad predictions/gao2021/${SAMPLE}_scMF.h5ad \
      --show_crosstab \
      > metrics/gao2021_${SAMPLE}.txt

done