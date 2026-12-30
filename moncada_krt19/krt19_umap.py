#!/usr/bin/env python3
"""PDAC_A/B: KRT19 and scMalignantFinder / PreCanCell / Cancer-Finder calls on the corrected signature-gene UMAP."""
from pathlib import Path
import numpy as np, pandas as pd, scipy.io, scipy.sparse as sp, anndata as ad
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = Path("/gpfs/research/fangroup/pb25e/malignant")
DS = R / "datasets/moncada_et_al_2020"; SPL = DS / "splits_moncada2020"
UMAP = R / "gr_revision1/moncada_old_umap_audit/results"
OUT = R / "gr_revision1/results/moncada_krt19"
CALL = {1: "#E8743B", 0: "#4C8CC9"}
genes = pd.read_csv(DS / "Data_Moncada2020_Pancreas/Genes.txt", header=None)[0].astype(str).tolist()

def krt19(s):
    M = scipy.io.mmread(SPL / f"rna/Exp.sample_{s}.mtx").tocsr()
    cells = pd.read_csv(SPL / f"rna/Exp.sample_{s}.cells_order.txt", header=None)[0].astype(str).tolist()
    if M.shape[0] == len(genes) and M.shape[1] == len(cells): M = M.T.tocsr()
    assert M.shape == (len(cells), len(genes)), (M.shape, len(cells), len(genes))
    lib = np.asarray(M.sum(1)).ravel(); j = genes.index("KRT19")
    raw = np.asarray(M[:, j].todense()).ravel()
    return pd.DataFrame({"krt19_count": raw, "krt19_lognorm": np.log1p(raw / np.maximum(lib, 1) * 1e4)}, index=cells)

def umap(s):
    u = pd.read_csv(UMAP / f"{s}_historical_signature_umap_corrected.tsv", sep="\t")
    idc = next((c for c in u.columns if c.lower() in ("cell_name", "cell", "barcode", "cellid")), u.columns[0])
    uc = [c for c in u.columns if "umap" in c.lower()][:2] or u.select_dtypes("number").columns[:2].tolist()
    print(f"[{s}] UMAP file columns: {u.columns.tolist()} -> id={idc}, xy={uc}")
    return u.set_index(u[idc].astype(str))[uc].set_axis(["x", "y"], axis=1)

def preds(s):
    t = pd.read_csv(SPL / f"cells_csv/Cells.sample_{s}.csv"); idc = "cell_name" if "cell_name" in t.columns else t.columns[0]
    df = pd.DataFrame({"truth": (t["cell_type"].astype(str) == "Malignant").astype(int).values}, index=t[idc].astype(str))
    sc = ad.read_h5ad(R / f"scmalignantFinder/predictions/moncada2020/sample_{s}_scMF.h5ad", backed="r").obs
    df["scMalignantFinder"] = (sc["scMalignantFinder_prediction"].astype(str) == "Malignant").astype(int).reindex(df.index)
    pc = pd.read_csv(R / f"benchmark/precancell/per_sample/results/moncada2020/{s}.precancell.tsv", sep="\t").set_index("Sample")
    df["PreCanCell"] = (pc["pred_label"].astype(str) == "cancer").astype(int).reindex(df.index)
    cf = pd.read_csv(R / f"benchmark/SequencingCancerFinder/results/per_sample/moncada2020/merged/sample_{s}.eval_merged.csv")
    df["Cancer-Finder"] = cf.set_index(cf["cell_name"].astype(str))["y_pred"].astype(int).reindex(df.index)
    return df

TOOLS = ["scMalignantFinder", "PreCanCell", "Cancer-Finder"]
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 5, figsize=(25, 10.5)); rows = []
for r, s in enumerate(["PDAC_A", "PDAC_B"]):
    d = preds(s).join(krt19(s), how="inner").join(umap(s), how="inner")
    print(f"[{s}] cells with UMAP + all labels: {len(d)}; missing calls: {d[TOOLS].isna().sum().to_dict()}")
    d["krt19_pos"] = (d["krt19_count"] > 0).astype(int)
    for t in TOOLS:
        v = d.dropna(subset=[t]); y, p = v["truth"], v[t].astype(int)
        grp = {"FP": (p == 1) & (y == 0), "TN": (p == 0) & (y == 0), "malignant": y == 1}
        rows.append(dict(sample=s, tool=t, n_FP=int(grp["FP"].sum()), n_TN=int(grp["TN"].sum()),
                         **{f"KRT19pos_frac_{k}": float(v.loc[m, "krt19_pos"].mean()) if m.any() else np.nan for k, m in grp.items()},
                         **{f"KRT19_mean_lognorm_{k}": float(v.loc[m, "krt19_lognorm"].mean()) if m.any() else np.nan for k, m in grp.items()}))
    panels = [("3CA labels", "truth"), ("KRT19 (log-normalized)", "krt19")] + [(t, t) for t in TOOLS]
    for c, (title, key) in enumerate(panels):
        ax = axes[r, c]
        if key == "krt19":
            o = np.argsort(d["krt19_lognorm"].values)
            sc_ = ax.scatter(d["x"].values[o], d["y"].values[o], c=d["krt19_lognorm"].values[o], cmap="viridis", s=8, linewidths=0, rasterized=True)
            cb = fig.colorbar(sc_, ax=ax, fraction=0.046, pad=0.02); cb.ax.tick_params(labelsize=12)
        else:
            v = d[key].fillna(0).astype(int).values; o = np.argsort(v, kind="stable")
            ax.scatter(d["x"].values[o], d["y"].values[o], c=np.vectorize(CALL.get)(v[o]), s=8, linewidths=0, rasterized=True)
            ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=CALL[1], label="Malignant", markersize=9),
                               Line2D([0], [0], marker="o", ls="", color=CALL[0], label="Normal", markersize=9)],
                      loc="best", fontsize=12, frameon=False)
        ax.set_title(f"{s}: {title}" if c == 0 else title, fontsize=15); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("UMAP1", fontsize=13); ax.set_ylabel("UMAP2" if c == 0 else "", fontsize=13)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(OUT / f"moncada_krt19_tools_umap.{ext}", dpi=300, bbox_inches="tight")
res = pd.DataFrame(rows); res.to_csv(OUT / "krt19_by_prediction_group.tsv", sep="\t", index=False, float_format="%.3f")
pd.set_option("display.width", 220); print("\n", res.round(3).to_string(index=False))
