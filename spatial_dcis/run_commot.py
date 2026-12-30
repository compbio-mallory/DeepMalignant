#!/usr/bin/env python
"""Run COMMOT (CellChat secreted signaling) on one Visium section.

Input is a Space Ranger `outs/` directory (filtered .h5, or filtered mtx folder
+ spatial/tissue_positions[_list].csv) or an .h5ad with raw counts in
.X and pixel coordinates in obsm['spatial'].  Coordinates are converted to
micrometres from the spot lattice (neighbouring spot centres are 100 um apart),
so --dis-thr is in um.

Spot labels (DeepMalignant calls, pathologist annotation, ...) come from one
or more CSV/TSV files whose first column is the spot barcode; every other column is
added to .obs and used as a grouping for cluster-level communication.

Outputs in <outdir>/<section>/:
  <section>_commot.h5ad              AnnData with COMMOT results
  spot_sender.tsv / spot_receiver.tsv  per-spot sender/receiver sums
  pathway_totals.tsv                  total signal per pathway (ranked)
  cluster_comm_<label>.tsv            cluster x cluster signal + permutation p
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc
import commot as ct
from scipy.spatial import cKDTree

DB = "cellchat"
VISIUM_SPOT_UM = 65.0  # Space Ranger spot_diameter_fullres refers to a 65 um reference spot
VISIUM_PITCH_UM = 100.0  # centre-to-centre distance of neighbouring spots


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_visium_mtx(path):
    """Space Ranger folder with filtered_feature_bc_matrix/ (mtx) but no .h5."""
    adata = sc.read_10x_mtx(os.path.join(path, "filtered_feature_bc_matrix"), var_names="gene_symbols")
    sp_dir = os.path.join(path, "spatial")
    new_fmt = os.path.join(sp_dir, "tissue_positions.csv")       # Space Ranger >= 2.0, has header
    old_fmt = os.path.join(sp_dir, "tissue_positions_list.csv")  # Space Ranger < 2.0, no header
    cols = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    if os.path.exists(new_fmt):
        pos = pd.read_csv(new_fmt)
        pos.columns = cols
    else:
        pos = pd.read_csv(old_fmt, header=None, names=cols)
    pos = pos.set_index("barcode")
    missing = adata.obs_names.difference(pos.index)
    if len(missing):
        sys.exit(f"{len(missing)} barcodes have no tissue position, e.g. {list(missing[:3])}")
    pos = pos.loc[adata.obs_names]
    adata.obs[["in_tissue", "array_row", "array_col"]] = pos[["in_tissue", "array_row", "array_col"]].values
    adata.obsm["spatial"] = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
    sf_path = os.path.join(sp_dir, "scalefactors_json.json")
    if os.path.exists(sf_path):
        with open(sf_path) as f:
            adata.uns["spatial"] = {"library": {"scalefactors": json.load(f)}}
    return adata


def load_section(path):
    if os.path.isdir(path):
        if os.path.exists(os.path.join(path, "filtered_feature_bc_matrix.h5")):
            adata = sc.read_visium(path)
        else:
            adata = read_visium_mtx(path)
    else:
        adata = sc.read_h5ad(path)
    adata.var_names_make_unique()
    return adata


def to_micrometres(adata, um_per_px=None):
    """Replace obsm['spatial'] (pixels) with um; keep the pixels in 'spatial_px'.

    Default calibration uses the spot lattice: median nearest-neighbour distance = 100 um.
    If Space Ranger scalefactors are present they are reported as a cross-check.
    """
    px = np.asarray(adata.obsm["spatial"], dtype=float)
    adata.obsm["spatial_px"] = px.copy()
    d, _ = cKDTree(px).query(px, k=2)
    nn_px = float(np.median(d[:, 1]))
    lattice = VISIUM_PITCH_UM / nn_px
    sf_est = None
    for lib in adata.uns.get("spatial", {}).values():
        sf = (lib or {}).get("scalefactors") or {}
        if "spot_diameter_fullres" in sf:
            sf_est = VISIUM_SPOT_UM / float(sf["spot_diameter_fullres"])
            break
    log(f"um/px: lattice={lattice:.4f} (median NN {nn_px:.1f} px)"
        + (f", scalefactors={sf_est:.4f}" if sf_est else ", no scalefactors"))
    if sf_est and abs(sf_est - lattice) / lattice > 0.1:
        log("WARNING: lattice and scalefactor calibrations differ by >10%; check coordinates")
    if um_per_px is None:
        um_per_px = lattice
    adata.obsm["spatial"] = px * um_per_px
    adata.uns["commot_um_per_px"] = float(um_per_px)
    return um_per_px


def add_labels(adata, csv_paths, min_match):
    label_cols = []
    for p in csv_paths:
        df = pd.read_csv(p, sep=None, engine="python", index_col=0)  # csv or tsv
        df.columns = [re.sub(r"\W+", "_", str(c)).strip("_") for c in df.columns]
        df.index = df.index.astype(str)
        shared = adata.obs_names.intersection(df.index)
        frac = len(shared) / adata.n_obs
        log(f"labels {os.path.basename(p)}: {len(shared)}/{adata.n_obs} spots matched ({frac:.1%})")
        if frac < min_match:
            sys.exit(f"Barcode match {frac:.1%} < {min_match:.0%} for {p}; check barcode format "
                     f"(e.g. '-1' suffix). First adata barcodes: {list(adata.obs_names[:3])}, "
                     f"first CSV barcodes: {list(df.index[:3])}")
        for col in df.columns:
            vals = df[col].reindex(adata.obs_names).astype(object)
            vals = vals.where(vals.notna(), "unlabeled").astype(str)
            adata.obs[col] = pd.Categorical(vals)
            label_cols.append(col)
    return label_cols


def drop_lr_level_obsp(adata, pathways):
    """Per-LR-pair n x n matrices dominate file size; keep pathway + total levels."""
    keep = {f"commot-{DB}-{p}" for p in pathways} | {f"commot-{DB}-total-total"}
    for k in list(adata.obsp.keys()):
        if k.startswith(f"commot-{DB}-") and k not in keep:
            del adata.obsp[k]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", required=True)
    ap.add_argument("--input", required=True, help="Space Ranger outs/ dir or .h5ad")
    ap.add_argument("--labels", default="", help="comma-separated CSV/TSV files, first column = barcode")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--dis-thr", type=float, default=200.0, help="signaling range in um (default 200)")
    ap.add_argument("--um-per-px", type=float, default=None, help="override lattice-based conversion")
    ap.add_argument("--signaling-type", default="Secreted Signaling",
                    help="'Secreted Signaling', 'Cell-Cell Contact', 'ECM-Receptor', or 'all'")
    ap.add_argument("--min-cell-pct", type=float, default=0.05)
    ap.add_argument("--top-pathways", type=int, default=10,
                    help="pathways (by total signal) for cluster-level tests and direction fields")
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--min-label-match", type=float, default=0.9)
    ap.add_argument("--keep-lr-obsp", action="store_true", help="keep per-LR-pair matrices (large)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    out = os.path.join(args.outdir, args.section)
    os.makedirs(out, exist_ok=True)
    np.random.seed(args.seed)

    log(f"loading {args.input}")
    adata = load_section(args.input)
    um_per_px = to_micrometres(adata, args.um_per_px)
    log(f"{adata.n_obs} spots x {adata.n_vars} genes; {um_per_px:.4f} um/px")

    label_cols = add_labels(adata, [p for p in args.labels.split(",") if p], args.min_label_match)

    # QC + normalisation (no HVG subsetting: LR genes must stay)
    sc.pp.filter_cells(adata, min_counts=1)
    sc.pp.filter_genes(adata, min_cells=3)
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, inplace=True)
    sc.pp.log1p(adata)

    sig = None if args.signaling_type.lower() == "all" else args.signaling_type
    df_lr = ct.pp.ligand_receptor_database(species="human", database="CellChat", signaling_type=sig)
    df_lr = ct.pp.filter_lr_database(df_lr, adata, heteromeric=True,
                                     filter_criteria="min_cell_pct", min_cell_pct=args.min_cell_pct)
    log(f"{len(df_lr)} LR pairs after filtering ({df_lr.iloc[:, 2].nunique()} pathways)")
    if len(df_lr) == 0:
        sys.exit("No LR pairs pass the expression filter; lower --min-cell-pct.")

    log(f"spatial_communication (dis_thr={args.dis_thr} um)")
    ct.tl.spatial_communication(adata, database_name=DB, df_ligrec=df_lr, dis_thr=args.dis_thr,
                                heteromeric=True, pathway_sum=True)

    sender = adata.obsm[f"commot-{DB}-sum-sender"]
    receiver = adata.obsm[f"commot-{DB}-sum-receiver"]
    sender.to_csv(os.path.join(out, "spot_sender.tsv"), sep="\t")
    receiver.to_csv(os.path.join(out, "spot_receiver.tsv"), sep="\t")

    pathways = sorted(df_lr.iloc[:, 2].unique())
    totals = pd.Series({p: float(adata.obsp[f"commot-{DB}-{p}"].sum()) for p in pathways},
                       name="total_signal").sort_values(ascending=False)
    totals.to_csv(os.path.join(out, "pathway_totals.tsv"), sep="\t", index_label="pathway")
    top = [p for p in totals.index[: args.top_pathways] if totals[p] > 0]
    log(f"top pathways: {', '.join(top)}")

    for p in [None] + top:
        ct.tl.communication_direction(adata, database_name=DB, pathway_name=p, k=5)

    rows = []
    for lab in label_cols:
        if adata.obs[lab].nunique() < 2:
            log(f"skip {lab}: fewer than 2 groups")
            continue
        for p in [None] + top:
            name = "total-total" if p is None else p
            log(f"cluster_communication {lab} / {name}")
            ct.tl.cluster_communication(adata, database_name=DB, pathway_name=p, clustering=lab,
                                        n_permutations=args.n_perm, random_seed=args.seed)
            res = adata.uns[f"commot_cluster-{lab}-{DB}-{name}"]
            m = res["communication_matrix"].stack().rename("signal")
            pv = res["communication_pvalue"].stack().rename("pvalue")
            df = pd.concat([m, pv], axis=1).reset_index()
            df.columns = ["sender", "receiver", "signal", "pvalue"]
            df.insert(0, "pathway", name)
            df.insert(0, "label", lab)
            rows.append(df)
    if rows:
        allc = pd.concat(rows, ignore_index=True)
        allc.insert(0, "section", args.section)
        for lab, d in allc.groupby("label"):
            d.to_csv(os.path.join(out, f"cluster_comm_{lab}.tsv"), sep="\t", index=False)

    if not args.keep_lr_obsp:
        drop_lr_level_obsp(adata, pathways)

    adata.uns["commot_run"] = json.dumps({k: v for k, v in vars(args).items()})
    adata.write_h5ad(os.path.join(out, f"{args.section}_commot.h5ad"), compression="gzip")
    log("done")


if __name__ == "__main__":
    main()