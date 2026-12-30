# Analysis code for the DeepMalignant manuscript

Custom scripts used to produce the results in:

> Bhattarai P, Yuan W, Chi H, Zhou XM, Mallory X. *Multi-modality Graph Representation Learning for Malignant Cell Identification from scRNA-seq using DeepMalignant.*

The DeepMalignant method itself is in the `main` branch. Input data are not included; their sources are listed in the manuscript's Data availability section. Paths in the scripts point to our cluster and must be changed to local paths before running. Scripts named `train.py`, `find_tumor_clusters.py` and `build_graph_inputs.py` refer to the `main` branch, and `infer.py` refers to Cancer-Finder.

## Model

`pipeline/` contains the model and the steps around it:

- **Model:** `gat_conv.py`, `models.py` and `train_rna_seeded.py`. Attention β is a softmax over the CNA neighbors, and α = A·β.
- **Malignant-cluster calling:** `auto_call_tumor_clusters.py`, a two-component Gaussian mixture with shared variance on cluster-median log(1 + mean|CNA|), with refinement of large ambiguous clusters.
- **Preprocessing and evaluation:** `eval_unsup_tumor_clusters.py` and the remaining files.

Settings for all reported results:

| Setting | Value |
|---|---|
| CNA bin variance threshold | ≥ 0.02 |
| CNA graph | kNN with *k* = 20, *p* = 4 |
| Hidden dimensions | (64, 16) |
| Attention heads | 1 |
| Learning rate | 10⁻³ |
| Epochs | 1000 |
| Clustering | Leiden, resolution 2.0 |
| Caller | `--center_mode none`, `--min_cluster_size_refine 500` (800 for large samples) |

Five seeds were used: 42–46.

## Where each result comes from

| Paper item | Folder |
|---|---|
| Fig. 2; Supplemental Table S1; Supplemental Data S1 | `benchmark_runs/`, `benchmarks/` (competing methods), `figures/` |
| Fig. 3A–B | `figures/` |
| Fig. 3C–D | `moncada_krt19/` |
| Table 2 | `ablation/` |
| Supplemental Fig. S10 | `attribution/` |
| Fig. 4A–C; Supplemental Table S2 | `gse185269/`, `cna_method_sensitivity/run_findmalignant_gse185269.R` |
| Fig. 4D; Supplemental Sec. S2.1 | `gse185269_sensitivity/` |
| Fig. 4E; Supplemental Sec. S2.2 | `cna_method_sensitivity/` |
| Supplemental Sec. S3.1–S3.2; Tables S3–S5 | `gse185269_sensitivity/arms/` |
| Supplemental Sec. S4; Table S6 | slurm accounting: `sacct -j <jobid> --format=JobID,Elapsed,MaxRSS,AllocCPUS` |
| Fig. 5; Fig. 6; Supplemental Fig. S3; Sec. S6; Table S9 | `spatial_dcis/` |
| Supplemental Sec. S5; Tables S7–S8; Figs. S4–S9 | `spatial_crc/`, `spatial_kidney_lung/` |
| Supplemental Sec. S7; Fig. S2 | `near_diploid/` |
| Fig. 7; Supplemental Table S10 | `perturbation/` |
| Supplemental Sec. S8 and S8.1; Fig. S11; Table S11 | `hyperparameter_tuning/`, `sensitivity_k_p/` |
| Supplemental Fig. S1 | `figures/` |

## Environments

`envs/` records the DeepMalignant environment (Python 3.9, TensorFlow 2.6.2). The competing methods and CNA inference tools were installed from their original sources, at the versions given in Supplemental Sec. S1.
