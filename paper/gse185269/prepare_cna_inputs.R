#!/usr/bin/env Rscript

root <- "/gpfs/research/fangroup/pb25e/malignant/gr_revision1"

input <- file.path(
  root,
  "results/gse185269/copykat",
  "GSE185269_copykat_result.rds"
)

outdir <- file.path(
  root,
  "results/gse185269/inputs"
)

dir.create(outdir, recursive=TRUE, showWarnings=FALSE)

res <- readRDS(input)
cna <- res$CNAmat

stopifnot(
  nrow(cna) == 12167,
  all(c("chrom", "chrompos", "abspos") %in% names(cna))
)

cell_cols <- grep("^scONE_GBM_", names(cna), value=TRUE)

stopifnot(
  length(cell_cols) == 1201,
  !anyDuplicated(cell_cols)
)

# Preserve genomic coordinate metadata separately.
coordinates <- cna[, c("chrom", "chrompos", "abspos")]

coordinates$feature_id <- sprintf(
  "copykat_bin_%05d",
  seq_len(nrow(coordinates))
)

write.csv(
  coordinates[, c("feature_id", "chrom", "chrompos", "abspos")],
  file.path(outdir, "GSE185269_CNA_coordinates.csv"),
  row.names=FALSE
)

# CopyKAT: genomic features x cells
X <- as.matrix(cna[, cell_cols, drop=FALSE])
storage.mode(X) <- "double"

stopifnot(all(is.finite(X)))

# DeepMalignant: cells x genomic features
X <- t(X)

rownames(X) <- cell_cols
colnames(X) <- coordinates$feature_id

output <- data.frame(
  cell_name=rownames(X),
  X,
  check.names=FALSE,
  row.names=NULL
)

write.csv(
  output,
  file.path(outdir, "GSE185269_CopyKAT_CNA_cells_by_bins.csv"),
  row.names=FALSE
)

cat("CNA cells:", nrow(X), "\n")
cat("CNA genomic features:", ncol(X), "\n")
cat("CNA range:", range(X), "\n")
cat("Nonfinite:", sum(!is.finite(X)), "\n")

cat("\nCNA preparation complete.\n")
