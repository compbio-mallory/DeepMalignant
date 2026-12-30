#!/usr/bin/env python3
"""CNA attenuation on the v2 seed-42 clusters (no retraining). Primary readout = the v2 tied caller.
Reuses perturbation/score/evaluation code from cna_gmm/02_signal_attenuation_readouts.py."""
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common_v2 import REV, V2, ARMS, TAG, ANN, NORMAL, load_run, find_config, tied_call

spec = importlib.util.spec_from_file_location(
    "att", str(REV / "scripts/sensitivity_gse185269/cna_gmm/02_signal_attenuation_readouts.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

pfx = V2 / "seed_42/run"
a = argparse.Namespace(percell=f"{pfx}.{TAG}.per_cell.tsv", meta=f"{pfx}.{TAG}.meta.json",
                       annotation=str(ANN), cna_csv=None, no_strict=False)
cells, C, meta = m.load_inputs(a)
clusters = cells["cluster"].to_numpy(); ids = np.sort(np.unique(clusters))
labels = cells["Clone_type"].to_numpy(); normal = labels == NORMAL
_, tumor0 = load_run(pfx)
cfg = find_config(clusters, cells["cna_burden"].to_numpy(), tumor0)
print("Tied-GMM setting:", cfg, "| clusters:", len(ids))


def readouts(Cp):
    s_cell = m.score_percell_median(Cp, clusters, ids)
    s_prof = m.score_profile(Cp, clusters, ids)
    return {"tied": tied_call(s_cell, cfg), "full": m.gmm_call(s_cell, "full")[0],
            "profile_tied": tied_call(s_prof, cfg)}


b0 = readouts(C)
r0, _ = m.evaluate(cells, ids, b0["tied"])
assert set(ids[b0["tied"]].tolist()) == tumor0 and abs(r0["f1"] - 0.9235) < 1e-3
print(f"Baseline reproduced: F1={r0['f1']:.4f}")
for k in ["full", "profile_tied"]:
    print(f"  unperturbed {k}: F1={m.evaluate(cells, ids, b0[k])[0]['f1']:.4f}")

rows = []
for mode in ["signal_only", "scale_all"]:
    for clone in m.CLONES:
        target = labels == clone
        for alpha in m.ALPHAS:
            for ro, called in readouts(m.perturb(C, target, normal, alpha, mode)).items():
                r, _ = m.evaluate(cells, ids, called)
                rows.append({"mode": mode, "readout": ro, "target_clone": clone, "alpha": alpha, **r})
df = pd.DataFrame(rows)
ARMS.mkdir(parents=True, exist_ok=True)
df.to_csv(ARMS / "signal_attenuation_v2.tsv", sep="\t", index=False, float_format="%.6g")
pd.set_option("display.width", 220)
t = df[(df.readout == "tied") & (df.target_clone == "GBM clone 3")]
print("\nClone 3, tied readout:")
print(t.pivot(index="alpha", columns="mode", values=["f1", "precision", "clone3_recall", "n_tumor_clusters"])
      .sort_index(ascending=False).round(3).to_string())
print("\nClones 1/2, min F1 over alpha (tied):")
print(df[(df.readout == "tied") & (df.target_clone != "GBM clone 3")].groupby(["mode", "target_clone"])["f1"]
      .agg(["min", "max"]).round(3).to_string())
print("\nClone 3, other readouts (F1):")
print(df[(df.readout != "tied") & (df.target_clone == "GBM clone 3")]
      .pivot_table(index="alpha", columns=["mode", "readout"], values="f1").sort_index(ascending=False).round(3).to_string())
print("Wrote", ARMS / "signal_attenuation_v2.tsv")
