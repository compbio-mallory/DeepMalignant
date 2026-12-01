#!/usr/bin/env python3
"""
R3 Q5 arm C on GSE185269: CNA-only representation + DeepMalignant's own readout.

  CNA matrix -> PCA -> kNN (k=30) -> Leiden (res=2.0, seeds 42..46)
  -> per-cell burden from DeepMalignant's per_cell.tsv (identical values)
  -> cluster median -> 2-comp GMM (full cov, random_state=42) -> higher mean = tumor

Only the clustering differs from DeepMalignant, so the comparison isolates the representation.
Also reports the oracle cluster F1 (majority DNA label per cluster): the best any readout
could do on that clustering. DNA labels are used for evaluation only.

Run in the scanpy env, from the project root:
  /gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python \
      gr_revision1/scripts/sensitivity_gse185269/arms/03_cna_only_arm.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.mixture import GaussianMixture

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
REV = ROOT / "gr_revision1"
BASE = REV / "results/gse185269"
PREFIX = BASE / "deepmalignant/run_public_var002.autocall2_centerNone_v1"
NORMAL = "Normal cell"
DNA_GROUPS = [NORMAL, "GBM clone 1", "GBM clone 2", "GBM clone 3"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--percell", default=f"{PREFIX}.per_cell.tsv")
    ap.add_argument("--meta", default=f"{PREFIX}.meta.json")
    ap.add_argument("--tumor_clusters", default=f"{PREFIX}.tumor_clusters.txt")
    ap.add_argument("--annotation", default=str(
        REV / "data/orthogonal_validation/GSE185269/original_geo/"
              "GSE185269_scONEseq_GBM_sample_annotation.csv.gz"))
    ap.add_argument("--cluster_cna", nargs="+", default=[
        str(BASE / "inputs/GSE185269_CopyKAT_CNA_var002.csv"), "META"],
        help="CNA matrices to cluster on; 'META' = the full-bin matrix used for the burden")
    ap.add_argument("--n_pcs", type=int, default=50)
    ap.add_argument("--n_neighbors", type=int, default=30)
    ap.add_argument("--resolution", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--out", default=str(REV / "results/gse185269/arms/cna_only_arm.tsv"))
    ap.add_argument("--no_strict", action="store_true")
    return ap.parse_args()


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_matrix(path, names):
    """Return a cells x features float32 matrix in `names` order, whatever the file orientation."""
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    want = set(names)
    if want <= set(df.index):
        df = df.loc[names]
    elif want <= set(df.columns):
        df = df[names].T
    else:
        raise ValueError(f"{path}: cell names found in neither index nor columns")
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.loc[:, df.notna().all(axis=0)]          # drop annotation columns (chrom, start, ...)
    return df.to_numpy(dtype=np.float32)


def leiden(X_pca, seed, k, res):
    ad = AnnData(np.zeros((X_pca.shape[0], 1), dtype=np.float32))
    ad.obsm["X_pca"] = X_pca
    sc.pp.neighbors(ad, n_neighbors=k, use_rep="X_pca", random_state=seed)
    try:
        sc.tl.leiden(ad, resolution=res, random_state=seed, flavor="leidenalg")
    except TypeError:                                 # older scanpy has no `flavor`
        sc.tl.leiden(ad, resolution=res, random_state=seed)
    return ad.obs["leiden"].astype(int).to_numpy()


def readout(clusters, burden):
    """DeepMalignant's readout, unchanged (cluster median -> 2-comp GMM -> higher mean)."""
    ids = np.sort(np.unique(clusters))
    s = np.array([np.median(burden[clusters == c]) for c in ids]).reshape(-1, 1)
    g = GaussianMixture(n_components=2, covariance_type="full", random_state=42).fit(s)
    tc = int(np.argmax(g.means_.ravel()))
    tumor = set(ids[g.predict_proba(s)[:, tc] >= 0.5].tolist())
    return np.isin(clusters, list(tumor)).astype(int), len(tumor), len(ids)


def scores(y, p):
    return {"f1": f1_score(y, p), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0)}


def oracle_f1(clusters, ev, y):
    """Assign each cluster its majority DNA label (annotated cells only)."""
    c = clusters[ev]
    pred = np.zeros_like(y)
    for k in np.unique(c):
        m = c == k
        pred[m] = int(y[m].mean() >= 0.5)
    return f1_score(y, pred)


def main():
    a = parse_args()
    meta = json.loads(resolve(a.meta).read_text())
    cells = pd.read_csv(resolve(a.percell), sep="\t")
    cells["cluster"] = cells["cluster"].astype(int)
    names = cells["cell_name"].astype(str).tolist()
    burden = cells["cna_burden"].to_numpy(dtype=np.float64)

    ann = pd.read_csv(resolve(a.annotation)).rename(columns={"cellid": "cell_name"})
    cells = cells.merge(ann[["cell_name", "Clone_type"]], on="cell_name",
                        how="left", validate="one_to_one")
    ev = cells["Clone_type"].isin(DNA_GROUPS).to_numpy()
    y = (cells.loc[ev, "Clone_type"] != NORMAL).astype(int).to_numpy()
    if not a.no_strict:
        assert len(cells) == 1201 and ev.sum() == 843

    rows = []
    # Sanity: DeepMalignant's own clusters through the same readout
    p, nt, nc = readout(cells["cluster"].to_numpy(), burden)
    orig = {int(x) for x in resolve(a.tumor_clusters).read_text().split()}
    assert nt == len(orig), "readout does not reproduce DeepMalignant's tumor cluster count"
    r = {"arm": "J_DeepMalignant (saved)", "matrix": "-", "seed": 42, "n_features": np.nan,
         "n_clusters": nc, "n_tumor_clusters": nt, **scores(y, p[ev]),
         "oracle_cluster_f1": oracle_f1(cells["cluster"].to_numpy(), ev, y)}
    if not a.no_strict:
        assert abs(r["f1"] - 0.9229) < 1e-4
    rows.append(r)

    for spec in a.cluster_cna:
        path = resolve(meta["args"]["cna_csv"]) if spec == "META" else resolve(spec)
        X = load_matrix(path, names)
        n_pcs = min(a.n_pcs, X.shape[1] - 1, X.shape[0] - 1)
        X_pca = PCA(n_components=n_pcs, random_state=0).fit_transform(X).astype(np.float32)
        print(f"{path.name}: {X.shape[1]} features -> {n_pcs} PCs")
        for seed in a.seeds:
            cl = leiden(X_pca, seed, a.n_neighbors, a.resolution)
            p, nt, nc = readout(cl, burden)
            rows.append({"arm": "C_CNA_only", "matrix": path.name, "seed": seed,
                         "n_features": X.shape[1], "n_clusters": nc, "n_tumor_clusters": nt,
                         **scores(y, p[ev]), "oracle_cluster_f1": oracle_f1(cl, ev, y)})

    df = pd.DataFrame(rows)
    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print("\nSeed mean ± SD (arm C):")
    print(df[df.arm == "C_CNA_only"].groupby("matrix")[["f1", "precision", "recall", "oracle_cluster_f1"]]
          .agg(["mean", "std"]).round(4).to_string())
    print("Wrote", out)


if __name__ == "__main__":
    main()
