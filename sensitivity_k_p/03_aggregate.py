#!/usr/bin/env python3
"""
Step 3 of the Gao k x p sensitivity sweep: metrics, heatmaps, LaTeX table, robustness numbers.

Run from /gpfs/research/fangroup/pb25e/malignant :
    python gr_revision1/scripts/sensitivity_k_p_gao/03_aggregate.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
BASE = ROOT / "gr_revision1/results/sensitivity_k_p_gao"
RUNS = BASE / "runs"
OUT = BASE / "summary"
OUT.mkdir(parents=True, exist_ok=True)

TAG = "sens_kp_legacy"
SAMPLES = ["DCIS1", "TNBC1", "TNBC2", "TNBC3"]
K_GRID = [5, 10, 20, 30, 50]
P_GRID = [1, 2, 4, 6, 8]
SEEDS = [42, 43, 44]
DEFAULT_K, DEFAULT_P = 20, 4
METRICS = ["precision", "recall", "f1", "acc"]

# Existing legacy-implementation runs, for a reproducibility check of the default cell
R3Q5 = ROOT / "gr_revision1/r3q5_aneuploid_lift/results"
LEGACY_TNBC = R3Q5 / "gao_tnbc_legacy_attention/{sid}/full/seed_{seed}/run.r3q5_legacy_attention.unsup_cluster_tumor_eval.summary.txt"
LEGACY_DCIS1_CSV = R3Q5 / "DCIS1_legacy_attention_5seed_summary.csv"


def parse_summary(f):
    text = Path(f).read_text()
    row = {}
    for m in METRICS:
        hit = re.search(rf"\b{m}\s*=\s*([0-9.]+)", text)
        if not hit:
            raise ValueError(f"Missing {m}: {f}")
        row[m] = float(hit.group(1))
    cm = re.search(r"TP FP FN TN\s*=\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", text)
    if not cm:
        raise ValueError(f"Missing confusion matrix: {f}")
    row.update(dict(zip(["tp", "fp", "fn", "tn"], map(int, cm.groups()))))
    n = re.search(r"cells_total_with_truth\s*=\s*(\d+)", text)
    if n and sum(row[x] for x in ["tp", "fp", "fn", "tn"]) != int(n.group(1)):
        raise ValueError(f"Confusion matrix does not sum to cells_total_with_truth: {f}")
    return row


def prefix(sid, k, p, seed):
    return RUNS / sid / f"k{k}_p{p}" / f"seed_{seed}" / "run"


def tumor_calls(sid, k, p, seed):
    pre = prefix(sid, k, p, seed)
    try:
        cells = Path(f"{pre}.cells.txt").read_text().split()
        labels = np.loadtxt(f"{pre}.{TAG}.labels.tsv", dtype=int).ravel()
        tumor = {int(x) for x in re.findall(r"-?\d+", Path(f"{pre}.{TAG}.tumor_clusters.txt").read_text())}
        if len(cells) != len(labels):
            return None
        return pd.Series([int(l in tumor) for l in labels], index=cells)
    except Exception:
        return None


# ---------------- collect ----------------
rows, missing = [], []
for sid in SAMPLES:
    for k in K_GRID:
        for p in P_GRID:
            for seed in SEEDS:
                f = Path(f"{prefix(sid, k, p, seed)}.{TAG}.unsup_cluster_tumor_eval.summary.txt")
                if not f.is_file():
                    missing.append(f"{sid} k={k} p={p} seed={seed}")
                    continue
                r = {"sample": sid, "k": k, "p": p, "seed": seed, **parse_summary(f)}
                ref, cur = tumor_calls(sid, DEFAULT_K, DEFAULT_P, seed), tumor_calls(sid, k, p, seed)
                if ref is not None and cur is not None:
                    common = ref.index.intersection(cur.index)
                    r["agree_vs_default"] = float((ref[common] == cur[common]).mean())
                rows.append(r)

if missing:
    print(f"[WARN] {len(missing)} runs missing, e.g.:", *missing[:10], sep="\n  ")
df = pd.DataFrame(rows)
df.to_csv(OUT / "per_run_metrics.csv", index=False)

agg = {m: ["mean", "std"] for m in METRICS}
if "agree_vs_default" in df:
    agg["agree_vs_default"] = ["mean"]
summ = df.groupby(["sample", "k", "p"]).agg(agg)
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.reset_index()
summ.to_csv(OUT / "mean_sd_metrics.csv", index=False)

# mean over the four samples (same convention as the SI hyperparameter section)
avg = df.groupby(["k", "p", "seed"])[["precision", "recall", "f1"]].mean().reset_index()
avg = avg.groupby(["k", "p"]).agg(precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
                                  f1_mean=("f1", "mean"), f1_sd=("f1", "std")).reset_index()
avg.to_csv(OUT / "mean_over_samples.csv", index=False)

# ---------------- reproducibility check of the default cell ----------------
print("\n=== REPRODUCIBILITY: sweep default (k=20, p=4) vs existing legacy runs ===")
for sid in ["TNBC1", "TNBC2"]:
    for seed in SEEDS:
        old = Path(str(LEGACY_TNBC).format(sid=sid, seed=seed))
        new = df[(df["sample"] == sid) & (df.k == DEFAULT_K) & (df.p == DEFAULT_P) & (df.seed == seed)]
        if old.is_file() and not new.empty:
            o = parse_summary(old)
            n = new.iloc[0]
            same = all(o[x] == n[x] for x in ["tp", "fp", "fn", "tn"])
            print(f"{sid} seed {seed}: existing F1={o['f1']:.4f} sweep F1={n.f1:.4f} "
                  f"{'IDENTICAL' if same else 'DIFFERENT'} confusion matrix")
if LEGACY_DCIS1_CSV.is_file():
    old = pd.read_csv(LEGACY_DCIS1_CSV)
    old = old[old.variant == "full"]
    for seed in SEEDS:
        o = old[old.seed == seed]
        new = df[(df["sample"] == "DCIS1") & (df.k == DEFAULT_K) & (df.p == DEFAULT_P) & (df.seed == seed)]
        if not o.empty and not new.empty:
            print(f"DCIS1 seed {seed}: existing F1={o.f1.iloc[0]:.4f} sweep F1={new.f1.iloc[0]:.4f}")

# ---------------- robustness numbers ----------------
print("\n=== ROBUSTNESS SUMMARY (F1, mean over seeds) ===")
for sid, g in summ.groupby("sample"):
    d = g[(g.k == DEFAULT_K) & (g.p == DEFAULT_P)]
    if d.empty:
        print(sid, ": default setting missing"); continue
    f0 = d.f1_mean.iloc[0]
    worst = g.loc[g.f1_mean.idxmin()]
    print(f"{sid}: default F1 = {f0:.4f} +/- {d.f1_std.iloc[0]:.4f}; grid {g.f1_mean.min():.4f}-{g.f1_mean.max():.4f}; "
          f"worst k={int(worst.k)} p={int(worst.p)} (drop {f0 - worst.f1_mean:.4f}); "
          f"within 0.02 of default: {(abs(g.f1_mean - f0) <= 0.02).sum()}/{len(g)}")
d = avg[(avg.k == DEFAULT_K) & (avg.p == DEFAULT_P)]
if not d.empty:
    f0 = d.f1_mean.iloc[0]
    print(f"MEAN OVER SAMPLES: default F1 = {f0:.4f}; grid {avg.f1_mean.min():.4f}-{avg.f1_mean.max():.4f}; "
          f"within 0.02 of default: {(abs(avg.f1_mean - f0) <= 0.02).sum()}/{len(avg)}")
    print("   by k (p=4):", {int(r.k): round(r.f1_mean, 4) for r in avg[avg.p == DEFAULT_P].itertuples()})
    print("   by p (k=20):", {int(r.p): round(r.f1_mean, 4) for r in avg[avg.k == DEFAULT_K].itertuples()})


# ---------------- heatmaps ----------------
def draw(ax, m, title):
    im = ax.imshow(m.values, vmin=0, vmax=1, cmap="viridis", origin="lower", aspect="auto")
    ax.set_xticks(range(len(P_GRID)), P_GRID)
    ax.set_yticks(range(len(K_GRID)), K_GRID)
    for i in range(len(K_GRID)):
        for j in range(len(P_GRID)):
            v = m.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v < 0.6 else "black")
    di, dj = K_GRID.index(DEFAULT_K), P_GRID.index(DEFAULT_P)
    ax.add_patch(plt.Rectangle((dj - .5, di - .5), 1, 1, fill=False, ec="red", lw=2))
    ax.set_title(title)
    ax.set_xlabel("sharpening exponent p")
    ax.set_ylabel("k (CNA kNN)")
    return im


fig, axes = plt.subplots(1, len(SAMPLES) + 1, figsize=(4.0 * (len(SAMPLES) + 1), 3.8))
for ax, sid in zip(axes, SAMPLES):
    g = summ[summ["sample"] == sid]
    im = draw(ax, g.pivot(index="k", columns="p", values="f1_mean").reindex(index=K_GRID, columns=P_GRID), sid)
im = draw(axes[-1], avg.pivot(index="k", columns="p", values="f1_mean").reindex(index=K_GRID, columns=P_GRID),
          "Mean of four samples")
fig.colorbar(im, ax=list(axes), label=f"F1 (mean of {len(SEEDS)} seeds)", shrink=0.85)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"sensitivity_k_p_gao_f1_heatmap.{ext}", bbox_inches="tight", dpi=300)

# ---------------- LaTeX table: mean over samples, F1 mean +/- sd over seeds ----------------
g = avg.set_index(["k", "p"])
latex = [r"\begin{table}[htbp]", r"\centering", r"\small",
         r"\caption{Sensitivity of DeepMalignant to the CNA kNN size $k$ and the sharpening exponent $p$ on the "
         rf"\textit{{Gao et al.}} per-sample dataset. Values are F1 scores averaged over the four samples, "
         rf"shown as mean $\pm$ s.d.\ across {len(SEEDS)} seeds; the default ($k={DEFAULT_K}$, $p={DEFAULT_P}$) is in bold.}}",
         r"\label{tab:sensitivity_k_p}",
         r"\begin{tabular}{l" + "c" * len(P_GRID) + "}", r"\toprule",
         "$k$ & " + " & ".join(f"$p={p}$" for p in P_GRID) + r" \\", r"\midrule"]
for k in K_GRID:
    cells = []
    for p in P_GRID:
        if (k, p) not in g.index:
            cells.append("--"); continue
        s = f"{g.loc[(k, p), 'f1_mean']:.3f} \\pm {g.loc[(k, p), 'f1_sd']:.3f}"
        cells.append(f"$\\mathbf{{{s}}}$" if (k, p) == (DEFAULT_K, DEFAULT_P) else f"${s}$")
    latex.append(f"{k} & " + " & ".join(cells) + r" \\")
latex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "table_sensitivity_k_p_gao.tex").write_text("\n".join(latex) + "\n")

print(f"\nSaved to {OUT}")
