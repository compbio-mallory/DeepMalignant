#!/usr/bin/env Rscript
# infercna findMalignant on GSE185269 with the bootstrap test turned off (use.bootstraps = FALSE):
# each bimodal fit is a single mixture fit. All other settings default; no reference cells; no DNA labels.
# samples = NULL: one tumor, so all cells form a single sample.
suppressPackageStartupMessages({ library(infercna); library(data.table) })
OUT <- "/gpfs/research/fangroup/pb25e/malignant/gr_revision1/results/sensitivity_cna_methods/gse185269/infercna"
cna <- readRDS(file.path(OUT, "GSE185269_infercna_native.rds"))
infercna::useGenome("hg38")
set.seed(42)
res <- infercna::findMalignant(cna, samples = NULL, use.bootstraps = FALSE, plot = FALSE)
if (isFALSE(res)) stop("findMalignant (no bootstrap) returned FALSE: no bimodal split found")
saveRDS(res, file.path(OUT, "GSE185269_infercna_findMalignant_nobootstrap.rds"))
grp <- rbindlist(lapply(names(res), function(g) data.table(cell_name = as.character(res[[g]]), group = g)))
fwrite(grp, file.path(OUT, "GSE185269_infercna_findMalignant_nobootstrap_groups.tsv"), sep = "\t")
# the evaluation and Fig. 4 scripts read this file
fwrite(grp, file.path(OUT, "GSE185269_infercna_findMalignant_groups.tsv"), sep = "\t")
print(grp[, .N, by = group])
cat("=== findMalignant (use.bootstraps = FALSE) done ===\n")
