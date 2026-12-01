# Analysis code for the DeepMalignant manuscript

This folder contains the custom scripts used to produce the results in

> Bhattarai P, Yuan W, Chi H, Zhou XM, Mallory X. *Multi-modality Graph Representation Learning for Malignant Cell Identification from scRNA-seq using DeepMalignant.*

The scripts below reproduce the benchmarks, validation, sensitivity, and interpretation analyses reported in the paper and its Supplementary Information (SI).

Input data are not included. Sources are listed in the manuscript's Data availability section.

## Folder overview

| Folder | Contents | Paper items |
|---|---|---|
| `original_pipeline/` | The exact preprocessing, graph construction, training, malignant-cluster calling, and evaluation scripts used to generate the benchmark results. The repository root holds a cleaned release of the same method. | Methods; all DeepMalignant results |
| `benchmark_runs/` | Per-sample DeepMalignant runs on the five scRNA-seq datasets (Gao, Qian, Lee, Moncada, Olalekan). | Fig. 2, Fig. 3A, Table 1, Table S10, Dataset S1 |
| `benchmarks/` | Wrapper, run, and evaluation scripts for the competing methods (scMalignantFinder, PreCanCell, Cancer-Finder, ikarus). The tools themselves are installed from their original sources. | Fig. 2, Fig. 3A, SI Sec. 2 |
| `figures/` | Plotting scripts for the scRNA-seq benchmark and the Moncada PDAC analysis. | Fig. 2, Fig. 3, Fig. S1 |
| `gse185269/` | Validation against DNA-derived clone annotations in the scONE-seq glioblastoma dataset, including runs of all six methods, evaluation, and runtime/memory measurement. | Fig. 4, Table 2, Table S2 |
| `gse185269_sensitivity/` | Sensitivity analyses on GSE185269: malignant-cell prevalence subsampling, joint vs. expression-only vs. CNA-only representations, CNA burden vs. sequencing depth, and reduced CNA contrast. | SI Sec. 4–5, Fig. S11, Tables S4–S7 |
| `cna_method_sensitivity/` | DeepMalignant with CNA profiles from CopyKAT, infercna, and inferCNVpy. | SI Sec. 4.1, Table S3 |
| `hyperparameter_tuning/` | Tuning of hidden dimensions, attention heads, and learning rate on the Gao samples. | SI Sec. 1, Fig. S2 |
| `sensitivity_k_p/` | Grid sweep over the CNA kNN size *k* and sharpening exponent *p* on the Gao samples. | SI Sec. 1.1, Table S1 |
| `ablation/` | Five-seed ablation on Moncada PDAC_A and PDAC_B: full model, constant edge weights, expression-only, and feature ablation. | Table 3 |
| `attribution/` | Gene–embedding correlation analysis and selection of top correlated genes. | Fig. S3, Dataset S2, Table 3 (feature ablation) |
| `perturbation/` | Pathway and CNA perturbation scores (V-measure) and the matched-size random null model, with the cancer hallmark gene sets in `signatures/`. | Fig. 7 |
| `spatial_dcis/` | DeepMalignant on the DCIS1 and DCIS2 Visium samples, comparison plots, and COMMOT cell–cell communication analysis. | Fig. 5, Fig. 6, Fig. S4 |
| `spatial_crc/` | Six pathologist-annotated colorectal cancer Visium sections (Valdeolivas et al. 2024): input preparation, CNA inference, all methods, evaluation, and figures. | SI Sec. 6.1, Table S8, Figs. S5–S8 |
| `spatial_kidney_lung/` | Kidney (KC3) and lung (LC2) FFPE Visium sections (Zenodo 14620362): same workflow as `spatial_crc/`. | SI Sec. 6.2, Table S9, Figs. S9–S10 |
| `envs/` | Python environment specification. | — |

## Running the scripts

 Each folder contains Python/R scripts and a `slurm/` subfolder (or `.slurm`/`.sbatch` files) with the exact commands and parameters used. Paths should be changed to local paths before running.

Settings used for all reported DeepMalignant results: CNA bins filtered at variance ≥ 0.02; CNA kNN graph with *k* = 20 and *p* = 4; hidden dimensions (64, 16), one attention head, learning rate 10⁻³; Leiden clustering of the latent space; malignant clusters called by a two-component Gaussian mixture on cluster-median CNA burden **without per-segment centering** (`--center_mode none`).