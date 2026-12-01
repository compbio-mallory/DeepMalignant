#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(Matrix)
  library(PreCanCell)
})

args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 1)

sample <- args[[1]]
stopifnot(startsWith(sample, "crc_sn"))

root <- "/gpfs/research/fangroup/pb25e/malignant"

input <- file.path(
  root, "gr_revision1/results/visium_r3q6",
  sample, "graph_inputs"
)

outdir <- file.path(
  root, "gr_revision1/results/visium_r3q6",
  sample, "benchmarks/precancell"
)

dir.create(outdir, recursive=TRUE, showWarnings=FALSE)

cat("Dataset:", sample, "\n")
cat("PreCanCell:", as.character(packageVersion("PreCanCell")), "\n")

# Existing graph input stores genes x spots.
con <- gzfile(file.path(input, "GeneExpression.mtx.gz"), "rt")
counts <- readMM(con)
close(con)

genes <- readLines(file.path(input, "Genes.txt"))
cells <- read.csv(
  file.path(input, "Cells.csv"),
  stringsAsFactors=FALSE,
  check.names=FALSE
)

stopifnot(
  "cell_name" %in% names(cells),
  nrow(counts) == length(genes),
  ncol(counts) == nrow(cells),
  !anyDuplicated(genes),
  !anyDuplicated(cells$cell_name),
  all(counts@x >= 0)
)

rownames(counts) <- genes
colnames(counts) <- cells$cell_name

cat("Count matrix:", dim(counts), "\n")

# Same preprocessing used in the original benchmark:
# CPM followed by log1p.
lib_size <- Matrix::colSums(counts)

stopifnot(all(lib_size > 0))

cpm <- t(t(counts) / lib_size * 1e6)
norm_mat <- log1p(cpm)

rm(cpm, counts)
gc()

cat("Running PreCanCell_data\n")

testdata <- PreCanCell_data(as.matrix(norm_mat))

rm(norm_mat)
gc()

cat("Running PreCanCell_classifier\n")

res <- PreCanCell_classifier(
  testdata,
  cores=as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "8"))
)

outfile <- file.path(
  outdir, paste0(sample, "_precancell.tsv")
)

write.table(
  res,
  file=outfile,
  sep="\t",
  quote=FALSE,
  row.names=FALSE
)

cat("\nResult dimensions:\n")
print(dim(res))

cat("\nResult preview:\n")
print(head(res))

cat("\nOutput:", outfile, "\n")
cat("PRECANCELL COMPLETED:", sample, "\n")
