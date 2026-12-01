#!/usr/bin/env python3
"""
R3 Q8 follow-up to 01_near_diploid_gmm.py (GSE185269, fixed clustering, no retraining).

Two perturbation modes for one DNA-defined clone at a time:
  scale_all   : C_i <- alpha * C_i                 (original design; shrinks signal AND noise)
  signal_only : C_i <- C_i - (1-alpha)(mu_clone - mu_normal)
                (shrinks only the clone's mean CNA departure from DNA-normal cells;
                 each cell keeps its own residual noise, so at alpha=0 the clone looks
                 like normal cells with realistic noise rather than a perfectly flat profile)

DNA labels are used only to DESIGN the perturbation and to EVALUATE; no readout sees them.

Readouts (all on the same fixed Leiden clusters):
  R0_original      : log1p(mean|C|) per cell -> cluster median -> 2-comp GMM (full cov) -> higher mean = tumor
  R1_tied          : same score, GMM with tied covariance (monotone single threshold in 1D)
  R2_profile_full  : log1p(mean_j |mean_{i in c} C_ij|) per cluster (noise averages out first) -> full-cov GMM
  R3_profile_tied  : profile score -> tied-cov GMM
  R4_ref_anchored  : optional (--ref_cells). Cluster mean profile vs mean of marker-defined reference
                     cells; tumor if distance exceeds a size-matched bootstrap null from reference cells.
                     Can return zero or all clusters as tumor. Reference cells must be chosen from
                     expression markers (e.g. immune/endothelial), NEVER from DNA labels.

Real-data checks: R0 at alpha=1 must reproduce the frozen predictions and F1 = 0.9229.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.mixture import GaussianMixture

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
REV = ROOT / "gr_revision1"
BASE = REV / "results/gse185269"
PREFIX = BASE / "deepmalignant/run_public_var002"
TAG = "autocall2_centerNone_v1"

ALPHAS = [1.0, 0.75, 0.50, 0.25, 0.10, 0.0]
CLONES = ["GBM clone 1", "GBM clone 2", "GBM clone 3"]
NORMAL = "Normal cell"
EXPECTED_COUNTS = {NORMAL: 450, "GBM clone 1": 15, "GBM clone 2": 17, "GBM clone 3": 361}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--percell", default=f"{PREFIX}.{TAG}.per_cell.tsv")
    ap.add_argument("--meta", default=f"{PREFIX}.{TAG}.meta.json")
    ap.add_argument("--annotation", default=str(
        REV / "data/orthogonal_validation/GSE185269/original_geo/"
              "GSE185269_scONEseq_GBM_sample_annotation.csv.gz"))
    ap.add_argument("--frozen", default=str(BASE / "evaluation/GSE185269_predictions_frozen.tsv"))
    ap.add_argument("--cna_csv", default=None, help="defaults to meta['args']['cna_csv']")
    ap.add_argument("--ref_cells", default=None,
                    help="optional txt of marker-defined reference cell names for R4")
    ap.add_argument("--n_boot", type=int, default=200)
    ap.add_argument("--ref_pval", type=float, default=0.01)
    ap.add_argument("--previous_metrics", default=str(
        REV / "results/sensitivity_gse185269/cna_gmm_v1/near_diploid_gmm_metrics.tsv"))
    ap.add_argument("--out", default=str(REV / "results/sensitivity_gse185269/cna_gmm_v2_signal_only"))
    ap.add_argument("--no_strict", action="store_true",
                    help="skip GSE185269-specific count/F1 assertions (for synthetic tests)")
    return ap.parse_args()


# ---------------------------------------------------------------- inputs
def load_inputs(a):
    meta = json.loads(Path(a.meta).read_text())
    margs = meta["args"]
    assert margs["center_mode"] == "none" and margs["cna_burden_mode"] == "mean_abs"
    assert margs["cluster_stat"] == "median" and margs["log1p_cna"] is True
    assert meta["refined"] is False, "refined labels: clusters in per_cell.tsv must be the final ones"

    cells = pd.read_csv(a.percell, sep="\t")
    assert list(cells.columns) == ["cell_name", "cluster", "cna_burden"]
    assert cells["cell_name"].is_unique
    cells["cluster"] = cells["cluster"].astype(int)

    cna_path = a.cna_csv or margs["cna_csv"]
    cna = pd.read_csv(cna_path, index_col=0)
    cna.index = cna.index.astype(str)
    missing = set(cells["cell_name"]) - set(cna.index)
    assert not missing, f"{len(missing)} cells missing from CNA matrix"
    # Same dtype path as auto_call_tumor_clusters_unsup_v2.py (float32 matrix)
    C = cna.loc[cells["cell_name"]].to_numpy(dtype=np.float32, copy=True)

    b = np.log1p(np.mean(np.abs(C), axis=1).astype(np.float64))
    assert np.allclose(b, cells["cna_burden"].to_numpy(), rtol=1e-5, atol=1e-6), \
        "Recomputed per-cell burden does not match saved per_cell.tsv (wrong CNA file or order)"

    ann = pd.read_csv(a.annotation).rename(columns={"cellid": "cell_name"})
    assert ann["cell_name"].is_unique
    cells = cells.merge(ann[["cell_name", "Clone_type"]], on="cell_name",
                        how="left", validate="one_to_one")
    if not a.no_strict:
        assert cells["Clone_type"].value_counts().to_dict() == EXPECTED_COUNTS
    return cells, C, meta


# ---------------------------------------------------------------- perturbation
def perturb(C, target, normal, alpha, mode):
    Cp = C.copy()
    if mode == "scale_all":
        Cp[target] *= np.float32(alpha)
    elif mode == "signal_only":
        mu_clone = C[target].mean(axis=0, dtype=np.float64)
        mu_norm = C[normal].mean(axis=0, dtype=np.float64)
        shift = ((1.0 - alpha) * (mu_clone - mu_norm)).astype(np.float32)
        Cp[target] -= shift
    else:
        raise ValueError(mode)
    return Cp


# ---------------------------------------------------------------- scores
def score_percell_median(C, clusters, ids):
    b = np.log1p(np.mean(np.abs(C), axis=1).astype(np.float64))
    return np.array([np.median(b[clusters == c]) for c in ids])


def score_profile(C, clusters, ids):
    return np.array([np.log1p(np.mean(np.abs(C[clusters == c].mean(axis=0, dtype=np.float64))))
                     for c in ids])


# ---------------------------------------------------------------- calling
def gmm_call(scores, cov):
    x = scores.reshape(-1, 1).astype(np.float64)
    g = GaussianMixture(n_components=2, covariance_type=cov, random_state=42).fit(x)
    means = g.means_.reshape(-1)
    tc = int(np.argmax(means))
    post = g.predict_proba(x)[:, tc]
    called = post >= 0.5
    order = np.argsort(scores, kind="stable")
    # monotone = once a cluster is called tumor, every higher-scoring cluster is too
    monotone = bool(np.all(np.diff(called[order].astype(int)) >= 0))
    var = np.asarray(g.covariances_).reshape(-1)
    info = {"gmm_mean_low": float(means.min()), "gmm_mean_high": float(means.max()),
            "gmm_var_tumor": float(var[tc] if var.size == 2 else var[0]),
            "gmm_var_normal": float(var[1 - tc] if var.size == 2 else var[0]),
            "monotone_in_score": monotone}
    return called, info


def ref_anchored_call(C, clusters, ids, ref_mask, n_boot, pval, rng):
    Cref = C[ref_mask]
    mu_ref = Cref.mean(axis=0, dtype=np.float64)
    nref = Cref.shape[0]
    called, pvals = [], []
    for c in ids:
        idx = clusters == c
        n = int(idx.sum())
        T = np.mean(np.abs(C[idx].mean(axis=0, dtype=np.float64) - mu_ref))
        null = np.empty(n_boot)
        for b in range(n_boot):
            pick = rng.choice(nref, size=n, replace=n > nref)
            null[b] = np.mean(np.abs(Cref[pick].mean(axis=0, dtype=np.float64) - mu_ref))
        p = (1 + np.sum(null >= T)) / (n_boot + 1)
        pvals.append(p)
        called.append(p < pval)
    return np.array(called), {"min_p": float(min(pvals)), "monotone_in_score": np.nan}


# ---------------------------------------------------------------- evaluation
def evaluate(cells, ids, called):
    tumor_ids = set(np.asarray(ids)[called].tolist())
    pred = cells["cluster"].isin(tumor_ids).to_numpy().astype(int)
    ev = cells["Clone_type"].isin([NORMAL] + CLONES).to_numpy()
    y = (cells.loc[ev, "Clone_type"] != NORMAL).astype(int).to_numpy()
    p = pred[ev]
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    row = {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
           "precision": prec, "recall": rec, "specificity": tn / max(1, tn + fp),
           "f1": 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec),
           "n_tumor_clusters": len(tumor_ids), "n_pred_malignant_all": int(pred.sum())}
    for c in CLONES:
        m = (cells["Clone_type"] == c).to_numpy()
        row[c.replace("GBM clone ", "clone") + "_recall"] = float(pred[m].mean()) if m.any() else np.nan
    return row, pred


# ---------------------------------------------------------------- main
def main():
    a = parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cells, C, meta = load_inputs(a)
    clusters = cells["cluster"].to_numpy()
    ids = np.sort(np.unique(clusters))
    labels = cells["Clone_type"].to_numpy()
    normal = labels == NORMAL

    ref_mask = None
    if a.ref_cells:
        ref_names = {x.strip() for x in Path(a.ref_cells).read_text().splitlines() if x.strip()}
        ref_mask = cells["cell_name"].isin(ref_names).to_numpy()
        assert ref_mask.sum() >= 20, "too few reference cells"
        print(f"Reference cells: {int(ref_mask.sum())}")

    def run_readouts(Cp):
        res = {}
        s_cell = score_percell_median(Cp, clusters, ids)
        s_prof = score_profile(Cp, clusters, ids)
        res["R0_original"] = gmm_call(s_cell, "full")
        res["R1_tied"] = gmm_call(s_cell, "tied")
        res["R2_profile_full"] = gmm_call(s_prof, "full")
        res["R3_profile_tied"] = gmm_call(s_prof, "tied")
        if ref_mask is not None:
            rng = np.random.default_rng(42)
            res["R4_ref_anchored"] = ref_anchored_call(Cp, clusters, ids, ref_mask,
                                                       a.n_boot, a.ref_pval, rng)
        return res

    # ---- baseline reproduction (alpha = 1, both modes identical)
    base = run_readouts(C)
    base_row, base_pred = evaluate(cells, ids, base["R0_original"][0])
    orig_tumor = {int(x) for x in Path(str(a.percell).replace(".per_cell.tsv", ".tumor_clusters.txt"))
                  .read_text().split()}
    assert set(np.asarray(ids)[base["R0_original"][0]].tolist()) == orig_tumor, \
        "R0 does not reproduce original tumor clusters"
    if not a.no_strict:
        assert np.isclose(base_row["f1"], 0.9229, atol=1e-4)
        frozen = pd.read_csv(a.frozen, sep="\t")
        chk = cells[["cell_name"]].assign(new=base_pred).merge(
            frozen[["cell_name", "predicted_malignant"]], on="cell_name", validate="one_to_one")
        assert np.array_equal(chk["new"].to_numpy(), chk["predicted_malignant"].to_numpy(dtype=int))
    print(f"Baseline reproduced: F1={base_row['f1']:.4f}")

    rows = []
    for mode in ["scale_all", "signal_only"]:
        for clone in CLONES:
            target = labels == clone
            if not target.any():
                continue
            for alpha in ALPHAS:
                Cp = perturb(C, target, normal, alpha, mode)
                for readout, (called, info) in run_readouts(Cp).items():
                    row, _ = evaluate(cells, ids, called)
                    rows.append({"mode": mode, "readout": readout, "target_clone": clone,
                                 "alpha": alpha, **row, **info})
            last = [r for r in rows if r["mode"] == mode and r["target_clone"] == clone
                    and r["readout"] == "R0_original"]
            print(mode, clone, " ".join(f"a={r['alpha']}:F1={r['f1']:.3f}" for r in last))

    df = pd.DataFrame(rows)
    df.to_csv(out / "signal_attenuation_readouts.tsv", sep="\t", index=False, float_format="%.6g")

    # ---- cross-check against 01_near_diploid_gmm.py results (scale_all + R0)
    prev = Path(a.previous_metrics)
    if prev.exists():
        p = pd.read_csv(prev, sep="\t")[["target_clone", "alpha", "f1"]]
        mine = df[(df["mode"] == "scale_all") & (df["readout"] == "R0_original")]
        cmp = mine.merge(p, on=["target_clone", "alpha"], suffixes=("", "_v1"))
        bad = cmp[~np.isclose(cmp["f1"], cmp["f1_v1"], atol=1e-4)]
        print(f"Cross-check vs v1: {len(cmp)} conditions, {len(bad)} mismatches")
        if len(bad):
            print(bad[["target_clone", "alpha", "f1", "f1_v1"]].to_string(index=False))

    (out / "metadata.json").write_text(json.dumps({
        "source_meta": a.meta, "modes": ["scale_all", "signal_only"],
        "alphas": ALPHAS, "readouts": sorted(df["readout"].unique().tolist()),
        "dna_labels_used_for": "perturbation design and evaluation only",
        "ref_cells": a.ref_cells, "retraining": False}, indent=2))
    print("Wrote", out / "signal_attenuation_readouts.tsv")


if __name__ == "__main__":
    main()
