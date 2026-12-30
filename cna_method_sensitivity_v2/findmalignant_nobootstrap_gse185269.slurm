#!/bin/bash
#SBATCH --job-name=GBM_findMalig_nb
#SBATCH --partition=genacc_q
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_cna_methods/findmalig_nb_%j.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/sensitivity_cna_methods/findmalig_nb_%j.err
set -euo pipefail
ROOT=/gpfs/research/fangroup/pb25e/malignant; R=$ROOT/gr_revision1; cd $ROOT
R_ENV=/gpfs/home/pb25e/.conda/envs/infercna_r
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
echo "=== 1. findMalignant, use.bootstraps = FALSE"
"$R_ENV/bin/Rscript" --vanilla $R/scripts/sensitivity_cna_methods/run_findmalignant_nobootstrap_gse185269.R
echo "=== 2. evaluate against DNA labels"
$PYBIN $R/scripts/sensitivity_cna_methods/eval_infercna_labels.py
echo "=== 3. Fig. 4 with seven methods"
$PYBIN $R/scripts/gse185269/figures/make_plot_v3.py $R/scripts/gse185269/figures/plot_dna_benchmark_v2.py $R/scripts/gse185269/figures/plot_dna_benchmark_v3.py
$PYBIN $R/scripts/gse185269/figures/plot_dna_benchmark_v3.py
echo "=== DONE"
