# Analysis code for the DeepMalignant manuscript

Custom scripts used to produce the results in:

> Bhattarai P, Yuan W, Chi H, Zhou XM, Mallory X. *Multi-modality Graph Representation Learning for Malignant Cell Identification from scRNA-seq using DeepMalignant.*

The DeepMalignant method itself is in the `main` branch. Input data are not included; their sources are listed in the manuscript's Data availability section. Paths in the scripts point to our cluster and must be changed to local paths before running. Each folder contains Python/R scripts together with the slurm files holding the exact commands and parameters used.

## Model version

All reported DeepMalignant results were produced with the code in `v2_model/`:

- **Attention:** β = softmax of the attention scores over the CNA neighbors; α = A·β, with no renormalization.
- **Caller:** `auto_call_tumor_clusters_unsup_v2_tied.py`, a two-component Gaussian mixture with shared variance on the cluster-median log(1 + mean|CNA|), with refinement of large ambiguous clusters and of the largest normal cluster.

Where both an older folder and a `_v2` folder exist, the `_v2` scripts produced the reported results. The older folder is kept for the steps the two share, such as input preparation, competing-method runs and gene sets.

Default settings:

| Setting | Value |
|---|---|
| CNA bin variance threshold | ≥ 0.02 |
| CNA graph | kNN with *k* = 20, *p* = 4 |
| Hidden dimensions | (64, 16) |
| Attention heads | 1 |
| Learning rate | 10⁻³ |
| Epochs | 1000 |
| Clustering | Leiden, resolution 2.0 |
| Caller | `--center_mode none`, `--min_cluster_size_refine 500` (800 for large samples), `--ambig_delta 0.12`, `--max_refine_clusters 3` |

Five seeds were used: 42–46.

## Where each result comes from

| Paper item | Folders |
|---|---|
| Methods: model and malignant-cluster calling | `v2_model/`, with preprocessing and graph construction in `original_pipeline/` |
| Fig. 2; Supplemental Table S1; Supplemental Data S1 | `benchmark_runs_v2/` (DeepMalignant), `benchmarks/` (scMalignantFinder, PreCanCell, Cancer-Finder, ikarus), `figures/plot_fig2_revised_four_panels.py` |
| Fig. 3A–B | `figures/plot_moncada_radar.py`, `figures/plot_moncada_genome_expression_heatmap.py` |
| Fig. 3C–D | `moncada_krt19/` |
| Table 2 (ablation) | `ablation_v2/` (trainer variants in `ablation/`) |
| Supplemental Fig. S10 (gene–embedding correlation) | `attribution/`, `attribution_v2/` |
| Fig. 4A–C; Supplemental Table S2 | `gse185269/` (inputs, CopyKAT, competing methods), `gse185269_v2/` (DeepMalignant, evaluation, figure), `cna_method_sensitivity_v2/run_findmalignant_gse185269.R` (inferCNA classifier) |
| Fig. 4D; Supplemental Sec. S2.1 (prevalence) | `gse185269_sensitivity/01_prepare_prevalence.py`, `gse185269_sensitivity_v2/` (95% and 97% subsets, training, evaluation, plots) |
| Fig. 4E; Supplemental Sec. S2.2 (CNA inference methods) | `cna_method_sensitivity/` (inferCNA, inferCNVpy inputs), `cna_method_sensitivity_v2/` |
| Supplemental Sec. S3.1; Tables S3–S4 | `gse185269_sensitivity_v2/arms_v2/` |
| Supplemental Sec. S3.2; Table S5 | `gse185269_sensitivity_v2/arms_v2/05_signal_attenuation_v2.py` |
| Supplemental Sec. S4; Table S6 (runtime, memory) | elapsed time and peak memory taken from slurm accounting: `sacct -j <jobid> --format=JobID,JobName,Elapsed,MaxRSS,AllocCPUS` |
| Fig. 5; Supplemental Fig. S3 | `spatial_dcis/` (`v2_visium_seed42.slurm`, `v2_dcis_5seeds.slurm`, `v2const_dcis_5seeds.slurm`, `plot_dcis_6panel_v2.py`, `plot_visium_v2_panels.py`) |
| Fig. 6; Supplemental Sec. S6; Table S9 | `spatial_dcis/` (`run_commot.py`, `make_deepmalignant_labels_v2.py`, `rebuild_dcis2_groups.py`, `dcis2_distance_matched.py`, `dcis2_fibroblast_mif.py`, `dcis2_fig6_*.py`) |
| Supplemental Sec. S5.1; Table S7; Figs. S4–S7 | `spatial_crc/` (see `PROTOCOL.md`; final evaluation in `panel_evaluate_and_plot_v2.py`) |
| Supplemental Sec. S5.2; Table S8; Figs. S8–S9 | `spatial_kidney_lung/` (see `PROTOCOL.md`; final evaluation in `panel_evaluate_and_plot_v2.py`) |
| Supplemental Sec. S7; Fig. S2 | `near_diploid/` |
| Fig. 7; Supplemental Table S10 | `perturbation/signatures/` (gene sets), `perturbation_v2/` (scores, matched-size null, z-test `ztest_null_v2.py`, figure) |
| Supplemental Sec. S8; Fig. S11 | `hyperparameter_tuning/`, `hyperparameter_tuning_v2/` |
| Supplemental Sec. S8.1; Table S11 | `sensitivity_k_p/`, `sensitivity_k_p_v2/` |
| Supplemental Fig. S1 | `figures/plot_all_gene_umap_ground_truth.py` |

## Environments

`envs/environment_deepmalignant.yml` and `envs/requirements_deepmalignant_pinned.txt` record the environment used for DeepMalignant: Python 3.9, TensorFlow 2.6.2. The competing methods and the CNA inference tools were installed from their original sources, at the versions given in Supplemental Sec. S1.
