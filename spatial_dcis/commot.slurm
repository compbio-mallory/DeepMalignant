#!/bin/bash
#
#SBATCH --job-name=commot
#
##### Account and Partition #### 
#SBATCH --account=maiziezhou_lab_phd
#SBATCH --partition=batch
#
##### Resources Required ####
###Basic
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=50
#SBATCH --mem=100GB
#SBATCH --time=07-00:00:00
#
###Advanced
##submit to a specific node/some specific nodes, add this command: #SBATCH --nodelist=[NODENAME]
#
##### Output and Error Information ####
#SBATCH --output=check_dir.out
#SBATCH --error=check_dir.err
#
##### Email Notification ####
#SBATCH --mail-user=weiman.yuan@vanderbilt.edu
#SBATCH --mail-type=END,FAIL

#now run normal batch commands
# note the "CMD BATCH is an R specific comm

source ~/.bashrc

##---------running commot-----------
conda activate commot
# python test.py

##---------analysis-----------
# python /data/maiziezhou_lab/Weiman/ST_CNV/pankaj/find_maniglant/02_heatmap_CT_LRcounts.py
# python /data/maiziezhou_lab/Weiman/ST_CNV/pankaj/find_maniglant/03_river_plot.py

# python ./find_maniglant/05_plot_topLR_CTpair_counts.py \
#   --h5ad commot_result/DCIS2/DCIS2_after_cluster_communication.h5ad \
#   --sample_name DCIS2 \
#   --database_name CellChat \
#   --cluster_key commot_celltype \
#   --out_dir analysis_output/topLR_CTpair_counts

mkdir -p analysis_output/spatial_direction_top20

for summary in sender receiver; do

tail -n +2 analysis_output/topLR_CTpair_counts/DCIS2_topLR_CTpair_counts.csv \
  | sort -t',' -k4,4nr \
  | head -20 \
  | cut -d',' -f3 \
  | xargs -I {} -P 4 bash -c '

LR="$1"
SUMMARY="$2"

echo "Running ${LR} ${SUMMARY}"

python ./find_maniglant/06_plot_spatial_direction.py \
  --h5ad commot_result/DCIS2/DCIS2_after_cluster_communication.h5ad \
  --sample_name DCIS2 \
  --database_name CellChat \
  --cluster_key commot_celltype \
  --pathway "${LR}" \
  --summary "${SUMMARY}" \
  --plot_method cell \
  --scale 0.012 \
  --grid_density 0.10 \
  --ndsize 4 \
  --out_dir analysis_output/spatial_direction_top20

' _ {} ${summary}

done

# conda deactivate 
# ml StdEnv/2023 r/4.5.0
# Rscript /data/maiziezhou_lab/Weiman/ST_CNV/pankaj/find_maniglant/01_circle_plot.R

