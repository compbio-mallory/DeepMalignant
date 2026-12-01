#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(copykat))

root <- "/gpfs/research/fangroup/pb25e/malignant"

input <- file.path(
  root,
  "gr_revision1/data/orthogonal_validation/GSE185269",
  "original_geo",
  "GSE185269_scONEseq_GBM_RNA_gene_counts_matrix.csv.gz"
)

outdir <- file.path(
  root,
  "gr_revision1/results/gse185269/copykat"
)

stopifnot(file.exists(input))
stopifnot(dir.exists(outdir))
stopifnot(as.character(packageVersion("copykat")) == "1.2.5")

# CopyKAT writes files into the working directory.
setwd(outdir)

cat("CopyKAT version:", as.character(packageVersion("copykat")), "\n")
cat("Input:", input, "\n")
cat("Output:", outdir, "\n")

# Original expression values: no rounding or normalization.
expr <- read.csv(
  gzfile(input),
  row.names = 1,
  check.names = FALSE
)

mat <- as.matrix(expr)
storage.mode(mat) <- "double"

stopifnot(
  nrow(mat) == 50098,
  ncol(mat) == 1210,
  !anyNA(mat),
  all(is.finite(mat)),
  all(mat >= 0),
  !anyDuplicated(rownames(mat)),
  !anyDuplicated(colnames(mat))
)

cat("Expression matrix:", nrow(mat), "genes x",
    ncol(mat), "cells\n")
cat("Fractional entries:",
    sum(abs(mat - round(mat)) > 1e-8), "\n")

cat("Starting label-blind CopyKAT inference\n")

result <- copykat::copykat(
  rawmat = mat,
  id.type = "S",
  cell.line = "no",
  ngene.chr = 5,
  min.gene.per.cell = 200,
  LOW.DR = 0.05,
  UP.DR = 0.1,
  win.size = 25,
  norm.cell.names = "",
  KS.cut = 0.1,
  sam.name = "GSE185269_GBM",
  distance = "euclidean",
  test.emd = "FALSE",
  output.seg = "FALSE",
  plot.genes = "FALSE",
  genome = "hg20",
  n.cores = as.integer(
    Sys.getenv("SLURM_CPUS_PER_TASK", "8")
  )
)

saveRDS(
  result,
  file = "GSE185269_copykat_result.rds"
)

cat("\nResult components:\n")
print(names(result))

if (!is.null(result$prediction)) {
  cat("\nPrediction distribution:\n")
  print(table(result$prediction$copykat.pred,
              useNA = "ifany"))
}

cat("\nCOPYKAT FINISHED SUCCESSFULLY\n")
