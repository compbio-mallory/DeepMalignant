"""Shared helpers for the GSE185269 v2 SI analyses (arms, depth, attenuation)."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.mixture import GaussianMixture

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
REV = ROOT / "gr_revision1"
BASE = REV / "results/gse185269"
V2 = BASE / "deepmalignant_v2"
ARMS = BASE / "arms_v2"
TAG = "autocall2_tied"
ANN = REV / "data/orthogonal_validation/GSE185269/original_geo/GSE185269_scONEseq_GBM_sample_annotation.csv.gz"
NORMAL = "Normal cell"
GROUPS = [NORMAL, "GBM clone 1", "GBM clone 2", "GBM clone 3"]

# Candidate GMM settings; the one that reproduces the caller's saved calls is used throughout.
GMM_CONFIGS = [dict(n_init=10, random_state=42), dict(n_init=1, random_state=42),
               dict(n_init=10, random_state=0), dict(n_init=1, random_state=0)]


def tied_call(scores, cfg, thr=0.5):
    x = np.asarray(scores, float).reshape(-1, 1)
    g = GaussianMixture(n_components=2, covariance_type="tied", **cfg).fit(x)
    tc = int(np.argmax(g.means_.ravel()))
    return g.predict_proba(x)[:, tc] >= thr


def cluster_medians(clusters, burden):
    ids = np.sort(np.unique(clusters))
    return ids, np.array([np.median(burden[clusters == c]) for c in ids])


def find_config(clusters, burden, expected_tumor):
    ids, s = cluster_medians(clusters, burden)
    for cfg in GMM_CONFIGS:
        if set(ids[tied_call(s, cfg)].tolist()) == set(expected_tumor):
            return cfg
    raise SystemExit("No tied-GMM setting reproduces the caller's tumor clusters; check the caller source.")


def call_clusters(clusters, burden, cfg):
    ids, s = cluster_medians(clusters, burden)
    tumor = set(ids[tied_call(s, cfg)].tolist())
    return np.isin(clusters, list(tumor)).astype(int), tumor


def load_run(prefix):
    """prefix = out_prefix of the caller (without tag). Returns per_cell df (+Clone_type) and tumor set."""
    pc = pd.read_csv(f"{prefix}.{TAG}.per_cell.tsv", sep="\t")
    pc["cluster"] = pc["cluster"].astype(int)
    tumor = {int(x) for x in Path(f"{prefix}.{TAG}.tumor_clusters.txt").read_text().split()}
    ann = pd.read_csv(ANN).rename(columns={"cellid": "cell_name"})
    pc = pc.merge(ann[["cell_name", "Clone_type"]], on="cell_name", how="left", validate="one_to_one")
    return pc, tumor


def metrics(clone_type, pred):
    ct = pd.Series(clone_type).to_numpy()
    ev = pd.Series(ct).isin(GROUPS).to_numpy()
    assert ev.sum() == 843
    y = (ct[ev] != NORMAL).astype(int); p = np.asarray(pred)[ev]
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    out = {"precision": prec, "recall": rec, "f1": 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec),
           "TP": tp, "FP": fp, "FN": fn}
    for c in GROUPS[1:]:
        m = ct == c; out[c.replace("GBM clone ", "clone") + "_recall"] = float(np.asarray(pred)[m].mean())
    return out
