#!/usr/bin/env python3
"""Combine per-task evaluations with arm C (CNA-only) into one table."""
import glob, pandas as pd
R = "/gpfs/research/fangroup/pb25e/malignant/gr_revision1/results/gse185269/arms/"
d = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(R + "eval/arm_*.tsv"))], ignore_index=True)
c = pd.read_csv(R + "cna_only_arm.tsv", sep="\t")
c = c[c.arm == "C_CNA_only"].assign(arm=lambda x: "cna_only_" + x.matrix.str.contains("var002").map({True: "var002", False: "allbins"}))
d = pd.concat([d, c[["arm", "seed", "n_clusters", "n_tumor_clusters", "f1", "precision", "recall", "oracle_cluster_f1"]]])
pd.set_option("display.width", 200)
print(d.round(4).to_string(index=False))
print("\nmean ± SD over seeds:")
print(d.groupby("arm")[["f1", "precision", "recall", "oracle_cluster_f1"]].agg(["mean", "std", "count"]).round(4).to_string())
d.to_csv(R + "three_arm_summary.tsv", sep="\t", index=False)
