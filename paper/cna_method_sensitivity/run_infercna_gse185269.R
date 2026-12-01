#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(Matrix)
  library(data.table)
  library(infercna)
})

ROOT <- "/gpfs/research/fangroup/pb25e/malignant/gr_revision1"
INPUT <- file.path(ROOT, "results/gse185269/inputs")
OUT <- file.path(
  ROOT, "results/sensitivity_cna_methods/gse185269/infercna"
)

dir.create(OUT, recursive=TRUE, showWarnings=FALSE)

cat("=== GSE185269 infercna ===\n")

# 1. Load existing RNA input
genes <- readLines(file.path(INPUT, "GSE185269_Genes.txt"))

cells <- fread(
  file.path(INPUT, "GSE185269_Cells.csv")
)$cell_name

X <- readMM(file.path(INPUT, "GSE185269_RNA.mtx"))

stopifnot(
  nrow(X) == length(genes),
  ncol(X) == length(cells),
  length(cells) == 1210,
  !anyDuplicated(genes),
  !anyDuplicated(cells)
)

rownames(X) <- genes
colnames(X) <- cells

# 2. Use the identical 1201-cell CopyKAT cohort
copykat_file <- file.path(
  INPUT, "GSE185269_CopyKAT_CNA_cells_by_bins.csv"
)

target_cells <- fread(
  copykat_file,
  select=1
)[[1]]

stopifnot(
  length(target_cells) == 1201,
  !anyDuplicated(target_cells),
  all(target_cells %in% cells)
)

X <- X[, target_cells, drop=FALSE]

cat("Selected cells:", ncol(X), "\n")

# 3. Load previously exported hg38 annotation
ann_file <- file.path(
  ROOT,
  "results/sensitivity_cna_methods/gse185269/",
  "annotations/infercna_hg38_genes.tsv"
)

ann <- fread(ann_file)

matched <- genes[genes %in% ann$symbol]

X <- X[matched, , drop=FALSE]

# Remove genes with no expression
keep <- Matrix::rowSums(X) > 0
X <- X[keep, , drop=FALSE]

cat("Matched expressed genes:", nrow(X), "\n")

stopifnot(nrow(X) >= 1000)

# 4. CPM normalization, without gene centering
lib <- Matrix::colSums(X)

stopifnot(all(is.finite(lib)), all(lib > 0))

X <- X %*% Diagonal(x=1e6/as.numeric(lib))
X <- as.matrix(X)

# Matrix multiplication can discard cell column names.
# Restore names using the verified canonical input ordering.
colnames(X) <- as.character(target_cells)

stopifnot(
  identical(colnames(X), as.character(target_cells)),
  !anyDuplicated(colnames(X)),
  ncol(X) == 1201
)

cat("Input cell names verified before infercna:", ncol(X), "\n")

stopifnot(
  all(is.finite(X)),
  all(X >= 0)
)

cat("CPM normalization complete\n")
cat("Matrix:", nrow(X), "genes x", ncol(X), "cells\n")

# 5. Use the same hg38 annotation
infercna::useGenome("hg38")

# 6. Infer relative CNA profiles
cat("Starting infercna\n")

cna <- infercna::infercna(
  m=X,
  refCells=NULL,
  window=100,
  range=c(-3, 3),
  n=NULL,
  noise=0.1,
  center.method="median",
  isLog=FALSE,
  verbose=TRUE
)

# Save raw native output before downstream validation.
# This prevents losing completed inference if export checks fail.
saveRDS(
  cna,
  file.path(OUT, "GSE185269_infercna_native_unvalidated.rds"),
  compress=TRUE
)

cat("Native inference output saved for inspection\\n")
cat("First output genes:",
    paste(head(rownames(cna), 5), collapse=", "), "\\n")
cat("Input genes:", nrow(X),
    "Output genes:", nrow(cna), "\\n")

# Diagnose and validate the returned CNA matrix
cat("Returned class:", paste(class(cna), collapse=", "), "\n")
cat("Returned dimensions:", paste(dim(cna), collapse=" x "), "\n")
cat("First input cells:", paste(head(target_cells, 3), collapse=", "), "\n")
cat("First output columns:", paste(head(colnames(cna), 3), collapse=", "), "\n")

stopifnot(
  is.matrix(cna),
  ncol(cna) == length(target_cells),
  !is.null(colnames(cna)),
  !anyDuplicated(colnames(cna)),
  all(is.finite(cna))
)

if (!setequal(colnames(cna), target_cells)) {
  missing <- setdiff(target_cells, colnames(cna))
  extra <- setdiff(colnames(cna), target_cells)

  cat("Missing cell IDs:", length(missing), "\n")
  cat("Unexpected cell IDs:", length(extra), "\n")
  cat("Missing examples:", paste(head(missing), collapse=", "), "\n")
  cat("Unexpected examples:", paste(head(extra), collapse=", "), "\n")

  stop("infercna output cell identities do not match input")
}

# Reorder columns explicitly to the canonical CopyKAT cell order
cna <- cna[, target_cells, drop=FALSE]

stopifnot(identical(colnames(cna), as.character(target_cells)))

cat("Cell alignment verified:", ncol(cna), "cells\n")

cat("CNA dimensions:", dim(cna), "\n")
cat("CNA range:", range(cna), "\n")

# 7. Preserve native infercna output
saveRDS(
  cna,
  file.path(OUT, "GSE185269_infercna_native.rds"),
  compress=TRUE
)

# 8. Export cells x CNA features for graph builder
cna_df <- as.data.frame(t(cna), check.names=FALSE)
cna_df <- data.frame(
  cell_name=rownames(cna_df),
  cna_df,
  check.names=FALSE
)

fwrite(
  cna_df,
  file.path(OUT, "GSE185269_infercna_CNA_cells_by_genes.csv")
)

# 9. Export feature metadata
feature_info <- data.frame(
  feature_id=rownames(cna),
  stringsAsFactors=FALSE
)

fwrite(
  feature_info,
  file.path(OUT, "GSE185269_infercna_features.tsv"),
  sep="\t"
)

cat("=== infercna completed successfully ===\n")
