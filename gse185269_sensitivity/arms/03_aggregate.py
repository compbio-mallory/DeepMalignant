#!/usr/bin/env python3
"""Combine per-run DNA evaluations of the three arms (identical v2 tied readout)."""
import glob, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common_v2 import ARMS
d = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(str(ARMS / "eval/*.tsv")))], ignore_index=True)
assert len(d) == 20, f"expected 20 runs (4 arms x 5 seeds), got {len(d)}"
pd.set_option("display.width", 220)
cols = ["precision", "recall", "f1", "oracle_cluster_f1", "clone1_recall", "clone2_recall", "clone3_recall", "n_tumor_clusters", "n_clusters"]
print(d[["arm", "seed"] + cols].round(4).to_string(index=False))
print("\nmean +/- SD (ddof 1) over seeds:")
print(d.groupby("arm")[cols[:7]].agg(["mean", "std"]).round(3).to_string())
print("\nper-seed F1:")
print(d.pivot(index="arm", columns="seed", values="f1").round(3).to_string())
d.to_csv(ARMS / "three_arm_summary_v2.tsv", sep="\t", index=False)
print("Wrote", ARMS / "three_arm_summary_v2.tsv")
