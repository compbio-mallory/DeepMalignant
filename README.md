# DeepMalignant

Unsupervised identification of malignant cells from scRNA-seq (and Visium spots) by combining gene expression with inferred copy number alterations (CNAs) in a graph attention autoencoder.

> Preprint: https://www.biorxiv.org/content/10.64898/2026.06.29.734828v1

<img width="2667" height="2257" alt="framework" src="https://github.com/user-attachments/assets/2691583e-e9fe-4022-89ef-18d7989d564a" />

## How it works

1. **Graph.** Cells are nodes. Node features are cancer-signature genes (CP10k, log1p). Edges link each cell to its *k* = 20 nearest neighbors by CNA cosine similarity, raised to the power *p* = 4.
2. **Encoder.** A two-layer graph attention autoencoder with a tied decoder. Attention is computed by a softmax over each cell's CNA neighbors (β) and then multiplied by the CNA edge weight (α = A·β). The model is trained with a reconstruction loss plus an InfoNCE contrastive loss.
3. **Clustering.** The latent space is clustered with Leiden.
4. **Labeling.** Clusters are labeled malignant or normal by a two-component, shared-variance Gaussian mixture on cluster-median CNA burden. Large ambiguous clusters are refined first.

No training labels or reference normal cells are needed.

## Installation

```bash
conda create -n deepmalignant python=3.9
conda activate deepmalignant
pip install -r requirements.txt
```

The tested versions are: TensorFlow 2.6.2, NumPy 1.19.5, SciPy 1.9.1, pandas 1.4.4, scikit-learn 1.6.1, leidenalg 0.11.0 and igraph 1.0.0.

## Input

| File | Content |
|---|---|
| `GeneExpression.mtx` | UMI counts, genes × cells (Matrix Market) |
| `Genes.txt` | gene names, one per row of the matrix |
| `Cells.csv` | cell table with a `cell_name` column, in matrix column order. For evaluation it also needs a `cell_type` column, where `Malignant` marks malignant cells. |
| `CNA.csv` | inferred CNA matrix, with cells as rows (first column `cell_name`) and genes or genomic bins as columns. Any inference tool can be used, for example CopyKAT or inferCNA. |
| `GeneSignatures.txt` | signature gene list used in the paper |

`test_data/` holds one example sample, DCIS1 from Gao et al. 2021, retrieved via the Curated Cancer Cell Atlas (3CA). Its `GroundLabels.csv` serves as `Cells.csv`.

## Quick start

```bash
mkdir -p results/run

# 1. remove low-variance CNA bins
python filter_cna.py --cna_csv test_data/CNA.csv --out_csv results/CNA_filtered.csv --min_var 0.02

# 2. build the graph
python build_graph_inputs.py --cna_csv results/CNA_filtered.csv --cells_csv test_data/GroundLabels.csv \
  --genes_txt test_data/Genes.txt --mtx test_data/GeneExpression.mtx --sig_genes_txt test_data/GeneSignatures.txt \
  --k 20 --power 4.0 --allow_missing_cna --out results/inputs.npz

# 3. train and cluster
python train.py --npz results/inputs.npz --hidden1 64 --hidden2 16 --epochs 1000 --lr 1e-3 \
  --clusterer leiden --latent_knn 30 --resolution 2.0 --lambda_contrast 0.25 --temperature 0.1 --n_neg 256 \
  --zscore_features --out_prefix results/run/deepmalig

# 4. label clusters malignant / normal
python find_tumor_clusters.py --cna_csv results/CNA_filtered.csv --names_txt results/run/deepmalig.cells.txt \
  --labels_tsv results/run/deepmalig.labels.tsv --latent_tsv results/run/deepmalig.latent.tsv \
  --out_prefix results/run/deepmalig --allow_missing_cna --center_mode none --cna_burden_mode mean_abs \
  --cluster_stat median --log1p_cna --tumor_posterior_thr 0.5 \
  --auto_refine --also_refine_big_normals --topk_big_normals 1 --min_cluster_size_refine 500 \
  --max_refine_clusters 3 --ambig_delta 0.12 --k_auto --k_min 2 --k_max 10

# 5. (optional) evaluate against known labels
python evaluate.py --cells_csv test_data/GroundLabels.csv --names_txt results/run/deepmalig.cells.txt \
  --labels_tsv results/run/deepmalig.labels.tsv --tumor_clusters_txt results/run/deepmalig.tumor_clusters.txt \
  --out_prefix results/run/deepmalig
```

On the test sample this takes a few minutes on CPU and gives F1 ≈ 0.99.

For large samples, `--min_cluster_size_refine 800` was used. Run `python <script>.py -h` to see all options.

## Output

| File | Content |
|---|---|
| `deepmalig.labels.tsv` | cluster assignment for each cell |
| `deepmalig.tumor_clusters.txt` | clusters labeled malignant |
| `deepmalig.per_cell.tsv` | cluster and CNA burden for each cell |
| `deepmalig.cluster_scores.tsv` | per-cluster CNA burden and GMM posterior |
| `deepmalig.latent.tsv` | learned embeddings |

## Reproducing the paper

All analysis scripts are in the [`supplement`](https://github.com/compbio-mallory/DeepMalignant/tree/supplement) branch, and a frozen copy of both branches is provided as Supplemental Code with the paper. The version used in the paper is tagged `v1.1`.

