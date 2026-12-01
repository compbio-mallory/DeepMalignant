conda_lib <- "/gpfs/home/pb25e/.conda/envs/precancell_r/lib/R/library"
.libPaths(c(conda_lib, .libPaths()))

library(Matrix)
library(irlba)
library(PreCanCell)

source(
  "/gpfs/research/fangroup/pb25e/malignant/benchmark/precancell/per_sample/scripts/run_precancell_one.R",
  chdir = FALSE
)
