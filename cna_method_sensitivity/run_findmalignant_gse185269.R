#!/usr/bin/env Rscript
# infercna's own malignant-cell calls (findMalignant) on GSE185269, from the CNA matrix
# already used for the CNA-method sensitivity experiment (same 1,201 cells, hg38, refCells = NULL).
# samples = NULL: all nuclei come from one tumor, so cells are treated as a single sample
# (this also avoids the per-sample branch of cnaCor, which fails in infercna 1.0.0 / scalop 1.1.0).
suppressPackageStartupMessages({ library(infercna); library(data.table) })
OUT <- "/gpfs/research/fangroup/pb25e/malignant/gr_revision1/results/sensitivity_cna_methods/gse185269/infercna"
cna <- readRDS(file.path(OUT, "GSE185269_infercna_native.rds"))
infercna::useGenome("hg38")
cat("CNA matrix:", paste(dim(cna), collapse = " x "), "\n")

# the same two per-cell quantities findMalignant uses (default gene quantiles 0.5 and 0.9)
co <- infercna::cnaCor(cna, gene.quantile = 0.5, samples = NULL)
si <- infercna::cnaSignal(cna, gene.quantile = 0.9)
fwrite(data.table(cell_name = names(co), cnaCor = as.numeric(co), cnaSignal = as.numeric(si[names(co)])),
       file.path(OUT, "GSE185269_infercna_cnaCor_cnaSignal.tsv"), sep = "\t")

set.seed(42)
res <- infercna::findMalignant(cna, samples = NULL, plot = FALSE)
if (isFALSE(res)) stop("findMalignant returned FALSE: no bimodal split found")
saveRDS(res, file.path(OUT, "GSE185269_infercna_findMalignant.rds"))
str(res, max.level = 1)
grp <- rbindlist(lapply(names(res), function(g) data.table(cell_name = as.character(res[[g]]), group = g)))
fwrite(grp, file.path(OUT, "GSE185269_infercna_findMalignant_groups.tsv"), sep = "\t")
print(grp[, .N, by = group])
cat("=== findMalignant done ===\n")
