#!/usr/bin/env Rscript

root <- "/gpfs/research/fangroup/pb25e/malignant"

for (sample in commandArgs(trailingOnly=TRUE)[1]) {

  cat("\n==========", sample, "==========\n")

  indir <- file.path(
    root, "gr_revision1/results/visium_r3q6",
    sample, "copykat"
  )

  outdir <- file.path(
    root, "gr_revision1/results/visium_r3q6",
    sample, "deepmalignant_input"
  )

  dir.create(outdir, recursive=TRUE, showWarnings=FALSE)

  result <- readRDS(file.path(
    indir, paste0(sample, "_copykat.rds")
  ))

  cn <- result$CNAmat
  pred <- result$prediction

  stopifnot(all(c("chrom", "chrompos", "abspos") %in%
                colnames(cn)))
  stopifnot(all(c("cell.names", "copykat.pred") %in%
                colnames(pred)))

  metadata <- cn[, c("chrom", "chrompos", "abspos"),
                 drop=FALSE]

  cna <- as.matrix(
    cn[, !colnames(cn) %in%
         c("chrom", "chrompos", "abspos"),
       drop=FALSE]
  )

  storage.mode(cna) <- "double"

  # Restore original Visium barcode format.
  barcodes <- sub("\\.1$", "-1", colnames(cna))

  stopifnot(!anyDuplicated(barcodes))
  colnames(cna) <- barcodes

  original <- readLines(file.path(
    root, "datasets/visium_r3q6",
    sample, "copykat_input/barcodes.txt"
  ))

  stopifnot(
    !anyDuplicated(original),
    all(barcodes %in% original)
  )

  # Align predictions by actual barcode, never by row order.
  idx <- match(barcodes, pred$cell.names)
  stopifnot(!anyNA(idx))

  aligned_pred <- data.frame(
    barcode=barcodes,
    copykat_pred=pred$copykat.pred[idx]
  )

  stopifnot(
    all(aligned_pred$copykat_pred != "not.defined")
  )

  # CNA QC, not ground-truth classification.
  cna_sd <- apply(cna, 2, sd)
  cna_burden <- colMeans(abs(cna))

  qc <- data.frame(
    barcode=barcodes,
    copykat_pred=aligned_pred$copykat_pred,
    cna_sd=cna_sd,
    mean_absolute_cna=cna_burden,
    row.names=NULL
  )

  saveRDS(cna, file.path(outdir, "cna_matrix.rds"))
  saveRDS(metadata, file.path(outdir, "genomic_bins.rds"))

  write.table(
    qc,
    file.path(outdir, "spot_cna_qc.tsv"),
    sep="\t", quote=FALSE, row.names=FALSE
  )

  writeLines(
    barcodes,
    file.path(outdir, "retained_barcodes.txt")
  )

  cat("Original spots:", length(original), "\n")
  cat("Matched CNA spots:", ncol(cna), "\n")
  cat("CNA bins:", nrow(cna), "\n")

  cat("\nCopyKAT predictions:\n")
  print(table(qc$copykat_pred))

  cat("\nCNA SD summary:\n")
  print(summary(qc$cna_sd))

  cat("\nMean absolute CNA summary:\n")
  print(summary(qc$mean_absolute_cna))

  cat("\nSaved:", outdir, "\n")
}
