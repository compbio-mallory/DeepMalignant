"""Write per-dataset long-format CSVs (dataset,sample,n_cells,method,metric,value) for the
four-panel benchmark plotting script: other methods from the benchmark CSV, DeepMalignant
('ours') from v2 seed 42.

Usage: python export_panels.py BENCH_CSV RESDIR TAG OUTDIR
Writes OUTDIR/{gao,qian,olalekan,lee,moncada}.csv
"""
import csv, glob, math, os, re, sys
import pandas as pd

BENCH_CSV, RESDIR, TAG, OUTDIR = sys.argv[1:5]
os.makedirs(OUTDIR, exist_ok=True)
DMAP = {"Gao et al": ("gao2021", "gao"), "Qian et al": ("qian2020", "qian"), "Lee et al": ("lee2020", "lee"),
        "Moncada et al": ("moncada2020", "moncada"), "Olalekan et al": ("olalekan2021", "olalekan")}
MKEY = {"scMalignantFinder": "scmalignantfinder", "PreCanCell": "precancell", "ikarus": "ikarus",
        "Cancer-Finder": "cancer-finder", "CopyKAT": "copykat"}


def num(x):
    try:
        return float(x)
    except ValueError:
        return float("nan")


rows = list(csv.reader(open(BENCH_CSV, encoding="utf-8-sig")))
long, i = [], 0
while i < len(rows):
    r = rows[i]
    if r and r[0] == "Dataset":
        ds, short = DMAP[r[1].strip()]
        heads = [c.strip() for c in rows[i + 1][1:] if c.strip()]
        samples = [re.sub(r"\s*\(.*", "", h).strip() for h in heads]
        ncells = [int(re.search(r"\((\d+)\)", h).group(1)) for h in heads]
        j = i + 3
        while j < len(rows) and rows[j] and rows[j][0].strip():
            meth = rows[j][0].strip()
            if meth in MKEY and "Unable" not in rows[j][1]:
                for k, (s, n) in enumerate(zip(samples, ncells)):
                    p, rc, f = (num(v) for v in (rows[j][1 + 3 * k: 4 + 3 * k] + ["", "", ""])[:3])
                    if math.isnan(f) and not math.isnan(rc):
                        f = 0.0
                    for metric, v in (("precision", p), ("recall", rc), ("F1", f)):
                        long.append(dict(dataset=short, sample=s, n_cells=n, method=MKEY[meth], metric=metric, value=v))
            j += 1
        for s, n in zip(samples, ncells):
            path = f"{RESDIR}/{ds}/{s}/seed_42/run.{TAG}.unsup_cluster_tumor_eval.summary.txt"
            if not os.path.isfile(path):
                print(f"[warn] missing {path}")
                continue
            m = dict(re.findall(r"(precision|recall|f1)=([0-9.]+)", open(path).read()))
            for metric, key in (("precision", "precision"), ("recall", "recall"), ("F1", "f1")):
                long.append(dict(dataset=short, sample=s, n_cells=n, method="ours", metric=metric, value=float(m[key])))
        i = j
    else:
        i += 1

df = pd.DataFrame(long)
for short, g in df.groupby("dataset"):
    out = f"{OUTDIR}/{short}.csv"
    g.to_csv(out, index=False)
    print(f"wrote {out}: {g['sample'].nunique()} samples, methods = {sorted(g.method.unique())}")
