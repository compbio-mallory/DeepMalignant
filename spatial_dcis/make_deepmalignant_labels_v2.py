#!/usr/bin/env python
"""Build per-spot DeepMalignant labels for COMMOT from the v2 (fixed-attention) calls.

Same output format as make_deepmalignant_labels.py, from the v2 seed-42 run instead
of the paper-era run_public_gmm readout:
    results/visium_v2/v2/<section>/seed_42/run.<TAG>.per_cell.tsv  (cell_name, cluster)
  + results/visium_v2/v2/<section>/seed_42/run.<TAG>.tumor_clusters.txt
  -> results/commot/labels_v2/<section>_deepmalignant.tsv   (barcode, DeepMalignant)

Cross-checks against evaluation_v2/all_predictions_with_pathology.tsv and reports
how far each section moved from the old labels in results/commot/labels/.

Run from gr_revision1/:  python scripts/commot/make_deepmalignant_labels_v2.py
"""
import os
import re
import sys

import pandas as pd

V2 = "results/visium_v2/v2"
SEED = "seed_42"
TAG = "autocall2_centerNone_v1"
EVAL_ROOT = "results/visium_r3q6"
EVAL_DIR = "evaluation_v2"
OLD = "results/commot/labels"
OUT = "results/commot/labels_v2"
SECTIONS = ["crc_sn048_a121573_rep1", "crc_sn048_a121573_rep2", "crc_sn048_a416371_rep1",
            "crc_sn048_a416371_rep2", "crc_sn123_a595688_rep1", "crc_sn123_a938797_rep1_x",
            "tls_kc3", "tls_lc2"]


def norm(v):
    s = str(v).strip().lower()
    if s in {"malignant", "tumor", "tumour", "cancer", "aneuploid", "1", "1.0", "true"}:
        return "Malignant"
    if s in {"normal", "non-malignant", "nonmalignant", "diploid", "0", "0.0", "false"}:
        return "Normal"
    return None


def cross_check(sec, calls):
    p = os.path.join(EVAL_ROOT, sec, EVAL_DIR, "all_predictions_with_pathology.tsv")
    if not os.path.exists(p):
        return "no evaluation_v2 file", None
    ev = pd.read_csv(p, sep="\t", index_col=0)
    ev.index = ev.index.astype(str)
    cols = [c for c in ev.columns if re.search(r"deep.?malignant", c, re.I)
            and not re.search(r"const", c, re.I)]
    if len(cols) != 1:
        return f"could not pick DeepMalignant column; columns = {list(ev.columns)}", None
    shared = calls.index.intersection(ev.index)
    a = calls.loc[shared]
    b = ev.loc[shared, cols[0]].map(norm)
    ok = b.notna()
    if ok.sum() == 0:
        return f"column '{cols[0]}' values not recognised: {ev[cols[0]].unique()[:5]}", None
    agree = float((a[ok] == b[ok]).mean())
    return f"vs evaluation_v2 '{cols[0]}': {agree:.1%} on {int(ok.sum())} spots", agree


def drift(sec, calls):
    """How far the v2 labels moved from the labels COMMOT analyses used before."""
    p = os.path.join(OLD, f"{sec}_deepmalignant.tsv")
    if not os.path.exists(p):
        return "no old label file"
    old = pd.read_csv(p, sep="\t", index_col=0)["DeepMalignant"]
    old.index = old.index.astype(str)
    shared = calls.index.intersection(old.index)
    if len(shared) == 0:
        return "old labels share no barcodes"
    changed = (calls.loc[shared] != old.loc[shared])
    n_old = int((old.loc[shared] == "Malignant").sum())
    n_new = int((calls.loc[shared] == "Malignant").sum())
    return (f"drift vs old: {changed.sum()}/{len(shared)} spots changed "
            f"({changed.mean():.1%}), malignant {n_old} -> {n_new}")


def main():
    os.makedirs(OUT, exist_ok=True)
    bad = []
    rows = []
    for sec in SECTIONS:
        d = os.path.join(V2, sec, SEED)
        pc_path = os.path.join(d, f"run.{TAG}.per_cell.tsv")
        tc_path = os.path.join(d, f"run.{TAG}.tumor_clusters.txt")
        for p in (pc_path, tc_path):
            if not os.path.exists(p):
                print(f"MISSING: {p}")
                sys.exit(1)
        pc = pd.read_csv(pc_path, sep="\t")
        for c in ("cell_name", "cluster"):
            if c not in pc.columns:
                print(f"{sec}: {pc_path} has no '{c}' column; columns = {list(pc.columns)}")
                sys.exit(1)
        with open(tc_path) as f:
            tumor = {int(x) for x in f.read().split()}
        calls = pd.Series(["Malignant" if c in tumor else "Normal" for c in pc["cluster"]],
                          index=pc["cell_name"].astype(str), name="DeepMalignant")
        calls.index.name = "barcode"
        if calls.index.duplicated().any():
            print(f"{sec}: duplicate barcodes in {pc_path}")
            sys.exit(1)
        calls.to_frame().to_csv(os.path.join(OUT, f"{sec}_deepmalignant.tsv"), sep="\t")

        chk, agree = cross_check(sec, calls)
        n_mal = int((calls == "Malignant").sum())
        print(f"{sec}: {len(calls)} spots, {n_mal} malignant "
              f"({n_mal / len(calls):.1%}), tumor clusters {sorted(tumor)}")
        print(f"    {chk}")
        print(f"    {drift(sec, calls)}")
        if agree is None or agree < 0.99:
            bad.append(sec)
        rows.append({"section": sec, "spots": len(calls), "malignant": n_mal,
                     "frac_malignant": n_mal / len(calls),
                     "tumor_clusters": " ".join(map(str, sorted(tumor)))})

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "summary.tsv"), sep="\t", index=False)
    if bad:
        print(f"\nCHECK: {', '.join(bad)} did not confirm >=99% agreement; paste this output.")
        sys.exit(1)
    print(f"\nAll sections agree with evaluation_v2. Labels in {OUT}/")


if __name__ == "__main__":
    main()
