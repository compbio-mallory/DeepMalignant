suppressPackageStartupMessages({
  library(Matrix)
  library(PreCanCell)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) {
  stop("Usage: Rscript run_precancell_one.R <dataset> <sample_id> <mtx_path> <genes_path> <cells_order_path> [cores] [out_path]")
}

dataset <- args[[1]]
sid     <- args[[2]]
mtx_p   <- args[[3]]
genes_p <- args[[4]]
cells_p <- args[[5]]
cores   <- if (length(args) >= 6) as.integer(args[[6]]) else 8
out_p   <- if (length(args) >= 7) args[[7]] else sprintf("precancell_%s_%s.tsv", dataset, sid)

cat("dataset:", dataset, "\n")
cat("sample :", sid, "\n")
cat("mtx    :", mtx_p, "\n")
cat("genes  :", genes_p, "\n")
cat("cells  :", cells_p, "\n")
cat("cores  :", cores, "\n")
cat("out    :", out_p, "\n\n")

counts <- readMM(mtx_p)

genes <- read.table(genes_p, header=FALSE, stringsAsFactors=FALSE)
gene_names <- genes[,1]

cell_names <- readLines(cells_p, warn = FALSE)
cell_names <- trimws(cell_names)
cell_names <- cell_names[nzchar(cell_names)]

# tolerate tiny split/export mismatch
max_trim <- 10

dr <- nrow(counts) - length(gene_names)
dc <- ncol(counts) - length(cell_names)

if (dr != 0) {
  if (abs(dr) <= max_trim) {
    k <- min(nrow(counts), length(gene_names))
    warning(sprintf("Row mismatch (mtx rows=%d, genes=%d). Trimming both to %d.",
                    nrow(counts), length(gene_names), k))
    counts <- counts[seq_len(k), , drop=FALSE]
    gene_names <- gene_names[seq_len(k)]
  } else {
    stop(sprintf("Row mismatch too large: mtx rows=%d, genes=%d",
                 nrow(counts), length(gene_names)))
  }
}

if (dc != 0) {
  if (abs(dc) <= max_trim) {
    k <- min(ncol(counts), length(cell_names))
    warning(sprintf("Col mismatch (mtx cols=%d, cells=%d). Trimming both to %d.",
                    ncol(counts), length(cell_names), k))
    counts <- counts[, seq_len(k), drop=FALSE]
    cell_names <- cell_names[seq_len(k)]
  } else {
    stop(sprintf("Col mismatch too large: mtx cols=%d, cells=%d",
                 ncol(counts), length(cell_names)))
  }
}

rownames(counts) <- gene_names
colnames(counts) <- cell_names

lib_size <- Matrix::colSums(counts)
cpm <- t(t(counts) / lib_size * 1e6)
norm_mat <- log1p(cpm)

testdata <- PreCanCell_data(as.matrix(norm_mat))
res <- PreCanCell_classifier(testdata, cores=cores)

dir.create(dirname(out_p), recursive=TRUE, showWarnings=FALSE)
write.table(res, file=out_p, sep="\t", quote=FALSE, row.names=FALSE)

cat("\nWrote:", out_p, "\n")
