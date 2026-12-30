#!/usr/bin/env python3
"""Fig. 4 (GSE185269): (A) bars; (B)(C) UMAP rows; (D) prevalence 5-97%; (E) CNA inputs, boxplots over seeds 42-46."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/gpfs/research/fangroup/pb25e/malignant")
a = ap.parse_args()
ROOT = Path(a.root); BASE = ROOT / "gr_revision1/results/gse185269"
CMP = BASE / "benchmarks/comparison_v2"; OUT = BASE / "figures"
PREV = ROOT / "gr_revision1/results/sensitivity_gse185269/prevalence_v1/summary_v2/per_run_metrics.tsv"

METHODS = ["DeepMalignant", "Ikarus", "scMalignantFinder", "PreCanCell", "CopyKAT", "CancerFinder", "infercna"]
COLORS = {"DeepMalignant": "#D55E00", "Ikarus": "#CC79A7", "scMalignantFinder": "#E69F00", "PreCanCell": "#009E73",
          "CopyKAT": "#56B4E9", "CancerFinder": "#7A7A7A", "infercna": "#1B5E20"}
NAMES = {m: m for m in METHODS}; NAMES["CancerFinder"] = "Cancer-Finder"; NAMES["Ikarus"] = "ikarus"; NAMES["infercna"] = "inferCNA"
CALL_COL = {1: "#E8743B", 0: "#4C8CC9"}
CLONE_COL = {"Normal cell": "#B8C4D6", "GBM clone 1": "#2CA02C", "GBM clone 2": "#9467BD", "GBM clone 3": "#D62728"}
CLONE_LAB = {"Normal cell": "Normal", "GBM clone 1": "Clone 1", "GBM clone 2": "Clone 2", "GBM clone 3": "Clone 3"}

# ---------------- CNA inputs per seed: CopyKAT = main v2 runs; infercna/inferCNVpy = evaluation_v2
SEEDS = [42, 43, 44, 45, 46]
REV = ROOT / "gr_revision1"
truth = pd.read_csv(REV / "data/orthogonal_validation/audit/GSE185269_eligible_843_cells.tsv", sep="\t")
truth["cellid"] = truth["cellid"].astype(str); assert len(truth) == 843
truth["y"] = (truth["Clone_type"] != "Normal cell").astype(int); assert truth["y"].sum() == 393
def prf(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)
rows = []
for s_ in SEEDS:
    d = REV / f"results/gse185269/deepmalignant_v2/seed_{s_}"
    pc = pd.read_csv(d / "run.autocall2_tied.per_cell.tsv", sep="\t"); pc["cell_name"] = pc["cell_name"].astype(str)
    tc = set(map(int, json.loads((d / "run.autocall2_tied.meta.json").read_text())["tumor_clusters"]))
    m_ = truth.merge(pc[["cell_name", "cluster"]], left_on="cellid", right_on="cell_name", how="left", validate="one_to_one")
    assert m_["cluster"].notna().all()
    pr, rc, f1 = prf(m_["y"].to_numpy(), m_["cluster"].astype(int).isin(tc).astype(int).to_numpy())
    rows.append(dict(method="CopyKAT", seed=s_, precision=pr, recall=rc, f1=f1))
    for m, lab in [("infercna", "inferCNA"), ("infercnvpy", "inferCNVpy")]:
        j = json.loads((REV / f"results/sensitivity_cna_methods/gse185269/evaluation_v2/{m}/seed_{s_}/GSE185269_dna_metrics.json").read_text())
        assert j["n_evaluable"] == 843
        rows.append(dict(method=lab, seed=s_, precision=j["precision"], recall=j["recall"], f1=j["f1"]))
CNA = pd.DataFrame(rows)
print("[CNA inputs] mean / s.d. over seeds 42-46\n", CNA.groupby("method")[["precision", "recall", "f1"]].agg(["mean", "std"]).round(4))
chk = CNA.groupby("method")["f1"].agg(["mean", "std"])
s42 = CNA[CNA.seed == 42].set_index("method")
assert abs(s42.loc["CopyKAT", "f1"] - 0.9235) < 1e-3 and abs(s42.loc["inferCNA", "f1"] - 0.2723) < 1e-3 and abs(s42.loc["inferCNVpy", "f1"] - 0.3907) < 1e-3
for m, mu in [("CopyKAT", 0.9230), ("inferCNA", 0.411), ("inferCNVpy", 0.323)]:
    assert abs(chk.loc[m, "mean"] - mu) < 2e-3, (m, chk.loc[m, "mean"])
CNA.to_csv(BASE / "figures/GSE185269_cna_inputs_per_seed.tsv", sep="\t", index=False, float_format="%.6g")
CNA_COL = {"CopyKAT": "#56B4E9", "inferCNA": "#1B5E20", "inferCNVpy": "#882255"}

# ---------------- predictions, metrics (must match saved benchmark)
pred = pd.read_csv(CMP / "GSE185269_all_methods_matched_predictions.tsv", sep="\t"); assert len(pred) == 843
pred["infercna"] = 0
for m in METHODS: pred[m] = pred[m].fillna(0).astype(int)
y = pred["dna_malignant"].to_numpy(); rows = []
for m in METHODS:
    pr, rc, f1 = prf(y, pred[m].to_numpy())
    rows.append({"method": m, "precision": pr, "recall": rc, "f1": f1})
met = pd.DataFrame(rows).set_index("method")
old = pd.read_csv(CMP / "GSE185269_all_methods_metrics.tsv", sep="\t").set_index("method")
for m in old.index:
    assert np.allclose(old.loc[m, ["precision", "recall", "f1"]].astype(float), met.loc[m, ["precision", "recall", "f1"]], atol=1e-9), m

U = pd.read_csv(OUT / "GSE185269_umap_843.tsv", sep="\t", index_col=0)
U.index = U.index.astype(str); U = U.loc[pred["cell_name"].astype(str)].to_numpy()

prev = pd.read_csv(PREV, sep="\t")
LEVELS = [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95, 97]
assert sorted(prev["pct_malignant"].unique()) == LEVELS and prev.groupby("pct_malignant").size().eq(5).all()

# ---------------- layout
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
fig = plt.figure(figsize=(16, 18.2))
gs = GridSpec(4, 4, figure=fig, height_ratios=[0.78, 1, 1, 1.05], hspace=0.36, wspace=0.08,
              top=0.95, bottom=0.04, left=0.06, right=0.99)
LAB = dict(fontsize=17, fontweight="bold", va="bottom", ha="right")

def style_bar_axis(ax):
    ax.set_facecolor("#EAEAF2"); ax.yaxis.grid(True, alpha=0.25, linestyle=":", zorder=0)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)

axA = fig.add_subplot(gs[0, :])
metrics, mlabels = ["recall", "precision", "f1"], ["Recall", "Precision", "F1 score"]
base = np.arange(3) * 1.95; off = np.linspace(-0.66, 0.66, len(METHODS)); bw = 0.19
for i, m in enumerate(METHODS):
    v = met.loc[m, metrics].to_numpy(float); xs = base + off[i]
    axA.bar(xs, v, width=bw, color=COLORS[m], edgecolor=COLORS[m], linewidth=1.2, alpha=0.75, zorder=3)
    for x, val in zip(xs, v):
        axA.text(x, (0.02 if val == 0 else val + 0.02), "0" if val == 0 else f"{val:.2f}", ha="center", va="bottom",
                 fontsize=12, color=COLORS[m] if val == 0 else "black", fontweight="bold" if val == 0 else None)
axA.set_xticks(base); axA.set_xticklabels(mlabels, fontsize=15); axA.set_ylabel("Score", fontsize=15)
axA.set_ylim(0, 1.13); axA.set_yticks([0, .2, .4, .6, .8, 1.0]); axA.tick_params(axis="y", labelsize=14)
axA.set_xlim(base[0] - 0.95, base[-1] + 0.95); style_bar_axis(axA)
axA.text(-0.025, 1.02, "A", transform=axA.transAxes, **LAB)
fig.legend(handles=[Line2D([0], [0], color=COLORS[m], lw=8, label=NAMES[m]) for m in METHODS], loc="upper center",
           ncol=len(METHODS), frameon=False, bbox_to_anchor=(0.5, 0.995), handlelength=1.2, columnspacing=1.0, fontsize=14)

panels = [("Original study (DNA labels)", None)] + [(NAMES[m], m) for m in METHODS]
order_idx = {c: k for k, c in enumerate(["Normal cell", "GBM clone 3", "GBM clone 2", "GBM clone 1"])}
LEG = dict(loc="center left", bbox_to_anchor=(0.0, 0.52), ncol=1, fontsize=14, frameon=False, handletextpad=0.2,
           borderaxespad=0.3)
for k, (title, m) in enumerate(panels):
    ax = fig.add_subplot(gs[1 + k // 4, k % 4])
    if m is None:
        o = np.argsort(pred["Clone_type"].map(order_idx).to_numpy(), kind="stable")
        cols = pred["Clone_type"].map(CLONE_COL).to_numpy()
        size = np.where(pred["Clone_type"].isin(["GBM clone 1", "GBM clone 2"]), 16, 7)
        ax.scatter(U[o, 0], U[o, 1], c=cols[o], s=size[o], linewidths=0, rasterized=True)
        ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=CLONE_COL[c], label=CLONE_LAB[c], markersize=9)
                           for c in CLONE_COL], **LEG)
    else:
        v = pred[m].to_numpy(); o = np.argsort(v, kind="stable")
        ax.scatter(U[o, 0], U[o, 1], c=np.vectorize(CALL_COL.get)(v[o]), s=7, linewidths=0, rasterized=True)
        ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=CALL_COL[1], label="Malignant", markersize=9),
                           Line2D([0], [0], marker="o", ls="", color=CALL_COL[0], label="Normal", markersize=9)], **LEG)
    ax.set_title(title, fontsize=15); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.6); s.set_color("#999999")
    if k % 4 == 0:
        ax.set_ylabel("UMAP2", fontsize=14)
        ax.text(-0.04, 1.03, "BC"[k // 4], transform=ax.transAxes, **LAB)
    ax.set_xlabel("UMAP1", fontsize=14)

sub = gs[3, :].subgridspec(1, 2, width_ratios=[1.6, 1.0], wspace=0.16)
axD = fig.add_subplot(sub[0, 0])
for metric, label, color in [("precision", "Precision", "#E69F00"), ("recall", "Recall", "#AA3377"), ("f1", "F1 score", "#222222")]:
    agg = prev.groupby("pct_malignant")[metric].agg(["mean", "std"]).reindex(LEVELS)
    x = agg.index.to_numpy(float); mu = agg["mean"].to_numpy(float); sd = agg["std"].to_numpy(float)
    axD.scatter(prev["pct_malignant"], prev[metric], s=16, color=color, alpha=0.20, edgecolors="none", zorder=2)
    axD.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=0.12, linewidth=0, zorder=1)
    axD.plot(x, mu, color=color, linewidth=2.2, marker="o", markersize=5, label=label, zorder=3)
axD.set_xlim(2, 100); axD.set_ylim(0, 1.035); axD.set_xticks(LEVELS)
axD.set_xticklabels(["\n97" if l == 97 else str(l) for l in LEVELS], fontsize=14)
axD.set_yticks(np.arange(0, 1.01, 0.2)); axD.tick_params(axis="y", labelsize=14)
axD.set_xlabel("Malignant-cell prevalence (%) in 400-cell subsets", fontsize=15); axD.set_ylabel("Score", fontsize=15)
axD.grid(axis="y", color="#D8DEE5", linewidth=0.7, alpha=0.8); axD.set_axisbelow(True)
for s in ["top", "right"]: axD.spines[s].set_visible(False)
axD.legend(loc="lower center", frameon=False, fontsize=14, ncol=3)
axD.text(-0.035, 1.02, "D", transform=axD.transAxes, **LAB)

axE = fig.add_subplot(sub[0, 1])
cm = ["CopyKAT", "inferCNA", "inferCNVpy"]; base = np.arange(3) * 1.0; off = np.array([-0.27, 0.0, 0.27]); bw = 0.22
BOX_LW, WHISKER_LW = 1.2, 1.0
for i, m in enumerate(cm):
    seq = [CNA.loc[CNA.method == m, metric].to_numpy(float) for metric in metrics]
    bp = axE.boxplot(seq, positions=base + off[i], widths=bw, sym="", whis=(0, 100), patch_artist=True, zorder=3)
    for o in bp["boxes"]: o.set(facecolor=matplotlib.colors.to_rgba(CNA_COL[m], 0.45), edgecolor=CNA_COL[m], linewidth=BOX_LW)
    for o in bp["whiskers"] + bp["caps"]: o.set(color=CNA_COL[m], linewidth=WHISKER_LW)
    for o in bp["medians"]: o.set(color="black", linewidth=BOX_LW)
rng = np.random.default_rng(0)
for i, m in enumerate(cm):
    for g, metric in enumerate(metrics):
        v = CNA.loc[CNA.method == m, metric].to_numpy(float); x0 = base[g] + off[i]
        axE.scatter(x0 + rng.uniform(-bw * 0.28, bw * 0.28, len(v)), v, s=22, color=CNA_COL[m],
                    edgecolors="black", linewidths=0.5, zorder=4)
axE.set_xticks(base); axE.set_xticklabels(mlabels, fontsize=15); axE.set_ylim(0, 1.05)
axE.set_yticks([0, .2, .4, .6, .8, 1.0]); axE.tick_params(axis="y", labelsize=14); axE.set_ylabel("Score", fontsize=15)
axE.set_xlim(-0.55, 2.55); style_bar_axis(axE)
axE.legend(handles=[Line2D([0], [0], color=CNA_COL[m], lw=6, label=m) for m in cm],
           loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=14, frameon=False,
           handlelength=1.0, columnspacing=0.85, borderaxespad=0.1)
axE.text(-0.06, 1.02, "E", transform=axE.transAxes, **LAB)

stem = OUT / "GSE185269_fig4_v4"
for ext in ["png", "pdf"]:
    fig.savefig(stem.with_suffix("." + ext), dpi=300, bbox_inches="tight", facecolor="white")
print("[SAVED]", stem.with_suffix(".pdf"))
