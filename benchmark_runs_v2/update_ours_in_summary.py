"""Copy the old per-dataset summary CSVs and replace the 'ours' rows with v2 results.

Usage: python update_ours_in_summary.py OLD_DIR RESDIR TAG SEED OUT_DIR
  OLD_DIR : folder with gao.csv, qian.csv, olalekan.csv, lee.csv (old benchmark summaries)
  RESDIR  : v2 results folder (…/gr_revision1/results/v2_all)
  TAG     : tumor-calling tag (autocall2_tied)
  SEED    : seed to report (42)
"""
import os, re, sys
import pandas as pd

OLD_DIR, RESDIR, TAG, SEED, OUT_DIR = sys.argv[1:6]
os.makedirs(OUT_DIR, exist_ok=True)
DS = {"gao": "gao2021", "qian": "qian2020", "olalekan": "olalekan2021", "lee": "lee2020", "moncada": "moncada2020"}
METRIC_KEY = {"recall": "recall", "precision": "precision", "f1": "f1", "f1 score": "f1"}


def norm(s):
    return re.sub(r"^sample_", "", str(s).strip(), flags=re.I).lower()


for short, ds in DS.items():
    if not os.path.isfile(f"{OLD_DIR}/{short}.csv"):
        print(f"[{short}] no {OLD_DIR}/{short}.csv, skipped"); continue
    old = pd.read_csv(f"{OLD_DIR}/{short}.csv")
    is_ours = old["method"].astype(str).str.strip().str.lower() == "ours"
    ours_old = old[is_ours]
    v2_dirs = {norm(d): d for d in os.listdir(f"{RESDIR}/{ds}")}
    new_rows, missing = [], []
    for _, r in ours_old.iterrows():
        d = v2_dirs.get(norm(r["sample"]))
        path = f"{RESDIR}/{ds}/{d}/seed_{SEED}/run.{TAG}.unsup_cluster_tumor_eval.summary.txt" if d else None
        if not path or not os.path.isfile(path):
            missing.append(str(r["sample"]))
            continue
        m = dict(re.findall(r"(precision|recall|f1)=([0-9.]+)", open(path).read()))
        r = r.copy()
        r["value"] = float(m[METRIC_KEY[str(r["metric"]).strip().lower()]])
        new_rows.append(r)
    if missing:
        sys.exit(f"[{short}] no v2 result for old samples: {sorted(set(missing))}")
    out = pd.concat([old[~is_ours], pd.DataFrame(new_rows)], ignore_index=True)
    out.to_csv(f"{OUT_DIR}/{short}.csv", index=False)
    n = pd.DataFrame(new_rows)["sample"].nunique()
    print(f"[{short}] replaced 'ours' for {n} samples; methods: {sorted(out['method'].astype(str).unique())}")
