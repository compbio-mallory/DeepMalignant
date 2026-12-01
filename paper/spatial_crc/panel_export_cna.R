#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 1)

sample <- args[1]
stopifnot(startsWith(sample, "crc_sn"))

root <- "/gpfs/research/fangroup/pb25e/malignant"

indir <- file.path(
  root, "gr_revision1/results/visium_r3q6",
  sample, "deepmalignant_input"
)

outdir <- file.path(
  root, "gr_revision1/results/visium_r3q6",
  sample, "graph_inputs"
)

dir.create(outdir, recursive=TRUE, showWarnings=FALSE)

cna <- readRDS(file.path(indir, "cna_matrix.rds"))
barcodes <- readLines(file.path(indir, "rna_barcodes.txt"))

stopifnot(
  is.matrix(cna),
  ncol(cna) == length(barcodes),
  identical(colnames(cna), barcodes),
  !anyNA(cna),
  all(is.finite(cna)),
  !anyDuplicated(barcodes)
)

# The public builder expects spots x CNA bins.
# Preserve continuous CNA values without rounding.
cna <- t(cna)

colnames(cna) <- paste0("bin_", seq_len(ncol(cna)))

outfile <- file.path(outdir, "CNA.csv")

write.csv(
  data.frame(
    cell_name=rownames(cna),
    cna,
    check.names=FALSE
  ),
  outfile,
  row.names=FALSE,
  quote=FALSE
)

cat("Sample:", sample, "\n")
cat("CNA spots x bins:", dim(cna), "\n")
cat("Written:", outfile, "\n")
