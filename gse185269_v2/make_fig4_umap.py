#!/usr/bin/env python3
"""New Fig. 4 for GSE185269: shared method legend; (A) grouped bars (recall, precision, F1) for seven
methods; (B) RNA UMAP of the 843 DNA-annotated nuclei coloured by the original study's DNA labels;
(C-I) the same UMAP coloured by each method's malignant/normal call.
infercna = findMalignant(), which made no malignant calls on this dataset (bimodality test failed),
so all its cells are shown as normal and its bars are 0."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/gpfs/research/fangroup/pb25e/malignant")
ap.add_argument("--n_pcs", type=int, default=30)
ap.add_argument("--n_neighbors", type=int, default=15)
a = ap.parse_args()
ROOT = Path(a.root); BASE = ROOT / "gr_revision1/results/gse185269"
CMP = BASE / "benchmarks/comparison_v2"; OUT = BASE / "figures"; OUT.mkdir(parents=True, exist_ok=True)

METHODS = ["DeepMalignant", "Ikarus", "scMalignantFinder", "PreCanCell", "CopyKAT", "CancerFinder", "infercna"]
COLORS = {"DeepMalignant": "#D55E00", "Ikarus": "#CC79A7", "scMalignantFinder": "#E69F00", "PreCanCell": "#009E73",
          "CopyKAT": "#56B4E9", "CancerFinder": "#7A7A7A", "infercna": "#0072B2"}
NAMES = {m: m for m in METHODS}; NAMES["CancerFinder"] = "Cancer-Finder"
UMAP_ORDER = ["DeepMalignant", "Ikarus", "scMalignantFinder", "PreCanCell", "CopyKAT", "CancerFinder", "infercna"]
CALL_COL = {1: "#E8743B", 0: "#4C8CC9"}                     # malignant / normal (as in the spatial figures)
CLONE_COL = {"Normal cell": "#B8C4D6", "GBM clone 1": "#2CA02C", "GBM clone 2": "#9467BD", "GBM clone 3": "#D62728"}
CLONE_LAB = {"Normal cell": "Normal", "GBM clone 1": "Clone 1", "GBM clone 2": "Clone 2", "GBM clone 3": "Clone 3"}

# ---------------- predictions (843 annotated cells) + infercna
pred = pd.read_csv(CMP / "GSE185269_all_methods_matched_predictions.tsv", sep="\t")
assert len(pred) == 843
pred["infercna"] = 0                                         # findMalignant made no malignant calls
for m in METHODS:
    pred[m] = pred[m].fillna(0).astype(int)

# ---------------- metrics (recomputed from the same table, so bars and UMAPs agree)
y = pred["dna_malignant"].to_numpy()
rows = []
for m in METHODS:
    p = pred[m].to_numpy(); tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    rows.append({"method": m, "precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "TP": tp, "FP": fp, "FN": fn})
met = pd.DataFrame(rows).set_index("method")
old = pd.read_csv(CMP / "GSE185269_all_methods_metrics.tsv", sep="\t").set_index("method")
for m in old.index:                                          # must match the saved benchmark exactly
    assert np.allclose(old.loc[m, ["precision", "recall", "f1"]].astype(float), met.loc[m, ["precision", "recall", "f1"]], atol=1e-9), m
print(met.round(4).to_string())
met.reset_index().to_csv(CMP / "GSE185269_all_methods_metrics_with_infercna.tsv", sep="\t", index=False, float_format="%.6g")
cl = []
for m in METHODS:
    r = {"method": m}
    for c in ["GBM clone 1", "GBM clone 2", "GBM clone 3"]:
        s = pred.loc[pred.Clone_type == c, m]; r[c] = f"{s.mean():.4f} ({int(s.sum())}/{len(s)})"
    s = pred.loc[pred.Clone_type == "Normal cell", m]; r["specificity"] = f"{1 - s.mean():.4f} ({int((s == 0).sum())}/{len(s)})"
    cl.append(r)
pd.DataFrame(cl).to_csv(CMP / "GSE185269_clone_recall_with_infercna.tsv", sep="\t", index=False)
print(pd.DataFrame(cl).to_string(index=False))

# ---------------- RNA UMAP of the 843 annotated nuclei
import scanpy as sc, scipy.io, anndata as ad
inp = BASE / "inputs"
genes = [l.strip() for l in open(inp / "GSE185269_Genes.txt") if l.strip()]
cells = pd.read_csv(inp / "GSE185269_Cells.csv")["cell_name"].astype(str).tolist()
X = scipy.io.mmread(str(inp / "GSE185269_RNA.mtx")).tocsr()
assert X.shape == (len(genes), len(cells))
A = ad.AnnData(X.T.tocsr().astype(np.float32), obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=genes))
A.var_names_make_unique()
A = A[pred["cell_name"].astype(str).to_numpy()].copy()
sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
sc.pp.highly_variable_genes(A, n_top_genes=2000); A = A[:, A.var.highly_variable].copy()
sc.pp.scale(A, max_value=10); sc.tl.pca(A, n_comps=a.n_pcs, random_state=0)
sc.pp.neighbors(A, n_neighbors=a.n_neighbors, n_pcs=a.n_pcs, random_state=0); sc.tl.umap(A, random_state=0)
U = A.obsm["X_umap"]
pd.DataFrame(U, index=A.obs_names, columns=["UMAP1", "UMAP2"]).to_csv(OUT / "GSE185269_umap_843.tsv", sep="\t")

# ---------------- figure
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
fig = plt.figure(figsize=(16, 13.2))
gs = GridSpec(3, 4, figure=fig, height_ratios=[0.78, 1, 1], hspace=0.28, wspace=0.08, top=0.93, bottom=0.04, left=0.06, right=0.99)

# A: bars
axA = fig.add_subplot(gs[0, :])
metrics, labels = ["recall", "precision", "f1"], ["Recall", "Precision", "F1 score"]
base = np.arange(3) * 1.95; off = np.linspace(-0.66, 0.66, len(METHODS)); bw = 0.19
for i, m in enumerate(METHODS):
    v = met.loc[m, metrics].to_numpy(float); xs = base + off[i]
    axA.bar(xs, v, width=bw, color=COLORS[m], edgecolor=COLORS[m], linewidth=1.2, alpha=0.75, zorder=3)
    for x, val in zip(xs, v):
        if val == 0:
            axA.text(x, 0.02, "0", ha="center", va="bottom", fontsize=9, color=COLORS[m], fontweight="bold")
        else:
            axA.text(x, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
axA.set_xticks(base); axA.set_xticklabels(labels, fontsize=14); axA.set_ylabel("Score", fontsize=15)
axA.set_ylim(0, 1.13); axA.set_yticks([0, .2, .4, .6, .8, 1.0]); axA.tick_params(axis="y", labelsize=11)
axA.set_xlim(base[0] - 0.95, base[-1] + 0.95); axA.yaxis.grid(True, alpha=0.25, linestyle=":", zorder=0)
axA.set_facecolor("#EAEAF2")                                 # same panel background as the previous Fig. 4
for s in ["top", "right"]: axA.spines[s].set_visible(False)

# B-I: UMAPs
panels = [("Original study (DNA labels)", None)] + [(NAMES[m], m) for m in UMAP_ORDER]
order_idx = {c: k for k, c in enumerate(["Normal cell", "GBM clone 3", "GBM clone 2", "GBM clone 1"])}  # small clones on top
for k, (title, m) in enumerate(panels):
    ax = fig.add_subplot(gs[1 + k // 4, k % 4])
    if m is None:
        o = np.argsort(pred["Clone_type"].map(order_idx).to_numpy(), kind="stable")
        cols = pred["Clone_type"].map(CLONE_COL).to_numpy()
        size = np.where(pred["Clone_type"].isin(["GBM clone 1", "GBM clone 2"]), 16, 7)
        ax.scatter(U[o, 0], U[o, 1], c=cols[o], s=size[o], linewidths=0, rasterized=True)
        hd = [Line2D([0], [0], marker="o", ls="", color=CLONE_COL[c], label=CLONE_LAB[c], markersize=7) for c in CLONE_COL]
        ax.legend(handles=hd, ncol=1, loc="center left", bbox_to_anchor=(0.0, 0.52),
                  fontsize=10, frameon=False, handletextpad=0.2, columnspacing=1.0)   # inside, in the empty middle-left gap
        ax.set_title(title, fontsize=13)
    else:
        v = pred[m].to_numpy(); o = np.argsort(v, kind="stable")
        ax.scatter(U[o, 0], U[o, 1], c=np.vectorize(CALL_COL.get)(v[o]), s=7, linewidths=0, rasterized=True)
        ax.set_title(title, fontsize=13)
        ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=CALL_COL[1], label="Malignant", markersize=7),
                           Line2D([0], [0], marker="o", ls="", color=CALL_COL[0], label="Normal", markersize=7)],
                  ncol=1, loc="center left", bbox_to_anchor=(0.0, 0.52), fontsize=10, frameon=False,
                  handletextpad=0.2, columnspacing=1.0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.6); s.set_color("#999999")
    if k % 4 == 0: ax.set_ylabel("UMAP2", fontsize=10)
    if k // 4 == 1: ax.set_xlabel("UMAP1", fontsize=10)
    ax.text(-0.04, 1.03, "BCDEFGHI"[k], transform=ax.transAxes, fontsize=17, fontweight="bold", va="bottom", ha="right")
axA.text(-0.025, 1.02, "A", transform=axA.transAxes, fontsize=17, fontweight="bold", va="bottom", ha="right")

fig.legend(handles=[Line2D([0], [0], color=COLORS[m], lw=8, label=NAMES[m]) for m in METHODS], loc="upper center",
           ncol=len(METHODS), frameon=False, bbox_to_anchor=(0.5, 0.995), handlelength=1.2, columnspacing=1.0, fontsize=13)
stem = OUT / "GSE185269_fig4_bars_umap"
for ext in ["png", "pdf"]:
    fig.savefig(stem.with_suffix("." + ext), dpi=300, bbox_inches="tight", facecolor="white")
print("[SAVED]", stem.with_suffix(".pdf"))
