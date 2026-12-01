#!/bin/bash
#SBATCH --job-name=crcp_prep
#SBATCH --partition=genacc_q
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
SAMPLE="${SAMPLE:?set SAMPLE}"
SECTION="${SECTION:?set SECTION}"
REV=/gpfs/research/fangroup/pb25e/malignant/gr_revision1
PY=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
echo "Prepare inputs: $SAMPLE ($SECTION) on $(hostname) at $(date)"
"$PY" -u "$REV/scripts/visium_r3q6/crc_panel/panel_prepare_inputs.py" "$SAMPLE" "$SECTION"
