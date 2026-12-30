"""Benchmark table + Fig. 2 for DeepMalignant v2 vs the five published methods.

Usage: python build_benchmark.py BENCH_CSV RESDIR TAG OUTDIR
DeepMalignant main run = seed 42 (fixed in advance); 5-seed mean +- SD reported alongside.
"""
import csv, glob, math, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BENCH_CSV, RESDIR, TAG, OUTDIR = sys.argv[1:5]
os.makedirs(OUTDIR, exist_ok=True)
DMAP = {"Gao et al": "gao2021", "Qian et al": "qian2020", "Lee et al": "lee2020",
        "Moncada et al": "moncada2020", "Olalekan et al": "olalekan2021"}
METHODS = ["DeepMalignant", "scMalignantFinder", "PreCanCell", "ikarus", "Cancer-Finder", "CopyKAT"]
COLORS = dict(zip(METHODS, ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#636363"]))


def num(x):
    try:
        return float(x)
    except ValueError:
        return float("nan")


def parse_bench(path):
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))
    out, i = [], 0
    while i < len(rows):
        r = rows[i]
        if r and r[0] == "Dataset":
            ds = DMAP[r[1].strip()]
            samples = [re.sub(r"\s*\(.*", "", c).strip() for c in rows[i + 1][1:] if c.strip()]
            j = i + 3
            while j < len(rows) and rows[j] and rows[j][0].strip():
                meth = rows[j][0].strip()
                ran = "Unable" not in rows[j][1]
                if meth != "ours" and ran:      # old DeepMalignant row is replaced by v2
                    for k, s in enumerate(samples):
                        p, rc, f = (num(v) for v in (rows[j][1 + 3 * k: 4 + 3 * k] + ["", "", ""])[:3])
                        if math.isnan(f) and not math.isnan(rc):
                            f = 0.0               # no true positives -> F1 = 0
                        out.append(dict(dataset=ds, sample=s, method=meth, precision=p, recall=rc, f1=f))
                j += 1
            i = j
        else:
            i += 1
    return pd.DataFrame(out)


def read_v2(resdir, tag, samples):
    seed_rows = []
    for ds, sid in samples:
        for path in sorted(glob.glob(f"{resdir}/{ds}/{sid}/seed_*/run.{tag}.unsup_cluster_tumor_eval.summary.txt")):
            m = dict(re.findall(r"(precision|recall|f1)=([0-9.]+)", open(path).read()))
            if len(m) == 3:
                seed = int(re.search(r"seed_(\d+)", path).group(1))
                seed_rows.append(dict(dataset=ds, sample=sid, seed=seed, **{k: float(v) for k, v in m.items()}))
    return pd.DataFrame(seed_rows)


bench = parse_bench(BENCH_CSV)
samples = bench[["dataset", "sample"]].drop_duplicates().itertuples(index=False, name=None)
seeds = read_v2(RESDIR, TAG, list(samples))
if seeds.empty:
    sys.exit(f"no v2 summaries found in {RESDIR} with tag {TAG}")

main = seeds[seeds.seed == 42].assign(method="DeepMalignant")[["dataset", "sample", "method", "precision", "recall", "f1"]]
allm = pd.concat([main, bench], ignore_index=True)

agg = seeds.groupby(["dataset", "sample"]).agg(
    n_seeds=("f1", "size"),
    precision_mean=("precision", "mean"), precision_sd=("precision", "std"),
    recall_mean=("recall", "mean"), recall_sd=("recall", "std"),
    f1_mean=("f1", "mean"), f1_sd=("f1", "std"), f1_min=("f1", "min")).reset_index()
agg.to_csv(f"{OUTDIR}/deepmalignant_5seed_per_sample.tsv", sep="\t", index=False, float_format="%.4f")

wide = allm.pivot_table(index=["dataset", "sample"], columns="method", values=["precision", "recall", "f1"])
wide.to_csv(f"{OUTDIR}/benchmark_per_sample_v2.tsv", sep="\t", float_format="%.4f")

pd.set_option("display.width", 220)
print(f"DeepMalignant seed-42 samples: {len(main)} / {bench[['dataset','sample']].drop_duplicates().shape[0]}")
med = allm.pivot_table(index="dataset", columns="method", values="f1", aggfunc="median")[METHODS]
med.loc["ALL"] = allm.groupby("method").f1.median()[METHODS]
med["DeepMalignant_5seed_mean"] = list(agg.groupby("dataset").f1_mean.median().reindex(med.index[:-1])) + [agg.f1_mean.median()]
print("\n=== median F1 ===")
print(med.round(4).to_string())
for metric in ("precision", "recall"):
    mm = allm.groupby("method")[metric].median()[METHODS]
    print(f"\nmedian {metric} (all samples): " + "  ".join(f"{k}={v:.4f}" for k, v in mm.items()))
fails = allm.assign(fail=allm.f1.fillna(0) < 0.5).groupby("method").agg(n=("f1", "size"), failures_F1_lt_0p5=("fail", "sum"))
print("\n=== failures (F1 < 0.5) ===")
print(fails.loc[METHODS].to_string())
print(f"\nDeepMalignant 5-seed: samples with any seed F1<0.5: {(agg.f1_min < 0.5).sum()} / {len(agg)}; "
      f"median per-sample SD of F1: {agg.f1_sd.median():.4f}")
med.to_csv(f"{OUTDIR}/median_f1_by_dataset.tsv", sep="\t", float_format="%.4f")

PANELS = [("(A) All five datasets", None),
          ("(B) Breast cancer, 10x (Gao et al., Qian et al.)", ["gao2021", "qian2020"]),
          ("(C) Colorectal cancer, 10x (Lee et al.)", ["lee2020"]),
          ("(D) Ovarian cancer, Drop-seq (Olalekan et al.)", ["olalekan2021"])]
METRICS = [("recall", "Recall"), ("precision", "Precision"), ("f1", "F1 score")]
plt.style.use("seaborn-v0_8")
fig, axes = plt.subplots(len(PANELS), 1, figsize=(10, 3.4 * len(PANELS)))
width, gap = 0.12, 0.25
stats_rows = []
for ax, (title, dss) in zip(axes, PANELS):
    d = allm if dss is None else allm[allm.dataset.isin(dss)]
    meths = [m for m in METHODS if d[d.method == m].f1.notna().any()]
    for gi, (metric, label) in enumerate(METRICS):
        base = gi * (len(METHODS) * width + gap)
        ref = d[d.method == "DeepMalignant"].set_index(["dataset", "sample"])[metric]
        for mi, m in enumerate(meths):
            v = d[d.method == m][metric].dropna().values
            if len(v) == 0:
                continue
            pos = base + mi * width
            ax.boxplot(v, positions=[pos], widths=width * 0.8, whis=(0, 100), showfliers=False,
                       patch_artist=False, medianprops=dict(color="black", lw=1.2),
                       boxprops=dict(color=COLORS[m], lw=1.2), whiskerprops=dict(color=COLORS[m], lw=1.2),
                       capprops=dict(color=COLORS[m], lw=1.2))
            if m != "DeepMalignant":
                other = d[d.method == m].set_index(["dataset", "sample"])[metric]
                pair = pd.concat([ref, other], axis=1, join="inner").dropna()
                if len(pair) >= 3 and pair.iloc[:, 0].ne(pair.iloc[:, 1]).any():
                    p = ttest_rel(pair.iloc[:, 0], pair.iloc[:, 1]).pvalue
                    stats_rows.append(dict(panel=title, metric=metric, method=m, n=len(pair), p=p,
                                           deepmalignant_median=pair.iloc[:, 0].median(), method_median=pair.iloc[:, 1].median()))
                    star = "**" if p < 0.01 else ("*" if p < 0.05 else "")
                    if star:
                        ax.text(pos, min(v.max() + 0.03, 1.07), star, ha="center", va="bottom", fontsize=10)
        ax.text(base + (len(meths) - 1) * width / 2, -0.17, label, ha="center", va="top", fontsize=10,
                transform=ax.get_xaxis_transform())
    ax.set_xticks([])
    ax.set_ylim(-0.02, 1.12)
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle=":", alpha=0.25)
    ax.grid(axis="x", visible=False)
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True); ax.spines[side].set_color("black")
    ax.set_title(title, y=-0.32, fontsize=11)
handles = [Patch(facecolor=COLORS[m], edgecolor=COLORS[m], label=m) for m in METHODS]
fig.legend(handles=handles, loc="upper center", ncol=len(METHODS), frameon=False, handlelength=1.6,
           handleheight=0.9, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=3.0)
fig.savefig(f"{OUTDIR}/fig2_benchmark_v2.png", dpi=300)
fig.savefig(f"{OUTDIR}/fig2_benchmark_v2.pdf")
pd.DataFrame(stats_rows).to_csv(f"{OUTDIR}/fig2_paired_ttests.tsv", sep="\t", index=False, float_format="%.4g")
print(f"\nwrote tables and {OUTDIR}/fig2_benchmark_v2.png/.pdf")
