#!/usr/bin/env python3
"""Fig. 3 C/D rows: 3CA, DeepMalignant, scMalignantFinder, PreCanCell, Cancer-Finder, KRT19 on the corrected UMAP."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.io, anndata as ad
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = Path("/gpfs/research/fangroup/pb25e/malignant")
DS = R / "datasets/moncada_et_al_2020"; SPL = DS / "splits_moncada2020"
UMAP = R / "gr_revision1/moncada_old_umap_audit/results"
OUT = R / "gr_revision1/results/moncada_krt19"
DM = {"PDAC_A": Path(sys.argv[1]), "PDAC_B": Path(sys.argv[2])}
CALL = {1: "#E8743B", 0: "#4C8CC9"}
genes = pd.read_csv(DS / "Data_Moncada2020_Pancreas/Genes.txt", header=None)[0].astype(str).tolist()

def dm_calls(p):
    pc = pd.read_csv(p, sep="\t"); idc = "cell_name" if "cell_name" in pc.columns else pc.columns[0]
    for c in ("is_tumor", "tumor", "pred", "y_pred", "pred_label", "call"):
        if c in pc.columns:
            v = pc[c].astype(str).str.lower().isin(["1", "true", "tumor", "malignant"]).astype(int)
            return pd.Series(v.values, index=pc[idc].astype(str))
    tum = {int(x) for x in Path(str(p).replace("per_cell.tsv", "tumor_clusters.txt")).read_text().split()}
    return pd.Series(pc["cluster"].isin(tum).astype(int).values, index=pc[idc].astype(str))

def krt19(s):
    M = scipy.io.mmread(SPL / f"rna/Exp.sample_{s}.mtx").tocsr()
    cells = pd.read_csv(SPL / f"rna/Exp.sample_{s}.cells_order.txt", header=None)[0].astype(str).tolist()
    if M.shape[0] == len(genes) and M.shape[1] == len(cells): M = M.T.tocsr()
    lib = np.asarray(M.sum(1)).ravel(); raw = np.asarray(M[:, genes.index("KRT19")].todense()).ravel()
    return pd.Series(np.log1p(raw / np.maximum(lib, 1) * 1e4), index=cells, name="krt19")

def table(s):
    t = pd.read_csv(SPL / f"cells_csv/Cells.sample_{s}.csv"); idc = "cell_name" if "cell_name" in t.columns else t.columns[0]
    d = pd.DataFrame({"3CA labels": (t["cell_type"].astype(str) == "Malignant").astype(int).values}, index=t[idc].astype(str))
    d["DeepMalignant"] = dm_calls(DM[s]).reindex(d.index)
    sc = ad.read_h5ad(R / f"scmalignantFinder/predictions/moncada2020/sample_{s}_scMF.h5ad", backed="r").obs
    d["scMalignantFinder"] = (sc["scMalignantFinder_prediction"].astype(str) == "Malignant").astype(int).reindex(d.index)
    pc = pd.read_csv(R / f"benchmark/precancell/per_sample/results/moncada2020/{s}.precancell.tsv", sep="\t").set_index("Sample")
    d["PreCanCell"] = (pc["pred_label"].astype(str) == "cancer").astype(int).reindex(d.index)
    cf = pd.read_csv(R / f"benchmark/SequencingCancerFinder/results/per_sample/moncada2020/merged/sample_{s}.eval_merged.csv")
    d["Cancer-Finder"] = cf.set_index(cf["cell_name"].astype(str))["y_pred"].astype(int).reindex(d.index)
    u = pd.read_csv(UMAP / f"{s}_historical_signature_umap_corrected.tsv", sep="\t").set_index("cell_name")
    u.index = u.index.astype(str)
    return d.join(krt19(s)).join(u[["UMAP1", "UMAP2"]], how="inner")

ORDER = ["3CA labels", "DeepMalignant", "scMalignantFinder", "PreCanCell", "Cancer-Finder", "KRT19 (log-normalized)"]
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
for s in DM:
    d = table(s)
    print(f"[{s}] cells: {len(d)}; missing: {d[ORDER[:5]].isna().sum().to_dict()}")
    fig, axes = plt.subplots(1, 6, figsize=(27, 4.8))
    for ax, key in zip(axes, ORDER):
        x, y = d["UMAP1"].values, d["UMAP2"].values
        if key.startswith("KRT19"):
            o = np.argsort(d["krt19"].values)
            sc_ = ax.scatter(x[o], y[o], c=d["krt19"].values[o], cmap="viridis", s=8, linewidths=0, rasterized=True)
            cax = ax.inset_axes([0.90, 0.55, 0.03, 0.40] if s == "PDAC_A" else [0.90, 0.05, 0.03, 0.40])
            cb = fig.colorbar(sc_, cax=cax); cb.ax.tick_params(labelsize=11)
        else:
            v = d[key].fillna(0).astype(int).values; o = np.argsort(v, kind="stable")
            ax.scatter(x[o], y[o], c=np.vectorize(CALL.get)(v[o]), s=8, linewidths=0, rasterized=True)
            ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=CALL[1], label="Malignant", markersize=9),
                               Line2D([0], [0], marker="o", ls="", color=CALL[0], label="Normal", markersize=9)],
                      loc="upper right", fontsize=12, frameon=False)
        ax.set_title(key, fontsize=16); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("UMAP1", fontsize=13); ax.set_ylabel("UMAP2" if ax is axes[0] else "", fontsize=13)
    fig.text(0.003, 0.5, s, rotation=90, va="center", ha="left", fontsize=17)
    fig.tight_layout(rect=(0.015, 0, 1, 1))
    for ext in ("png", "pdf"): fig.savefig(OUT / f"{s}_umap_row.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
print("Saved", OUT / "PDAC_A_umap_row.*", OUT / "PDAC_B_umap_row.*")
