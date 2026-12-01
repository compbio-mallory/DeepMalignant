#!/bin/bash
#SBATCH --job-name=crcp_check
#SBATCH --partition=genacc_q
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
SAMPLE="${SAMPLE:?set SAMPLE}"
REV=/gpfs/research/fangroup/pb25e/malignant/gr_revision1
PY=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
"$PY" -u "$REV/scripts/visium_r3q6/crc_panel/panel_applicability.py" "$SAMPLE"
