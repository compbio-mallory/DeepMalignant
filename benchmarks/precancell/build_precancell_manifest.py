#!/usr/bin/env python3
import argparse
import os
import re
import glob
import pandas as pd

ROOT = "/gpfs/research/fangroup/pb25e/malignant"

DATASETS = {
    "lee2020": {
        "split_dir": f"{ROOT}/datasets/lee_et_al_2020/splits_lee2020",
        "data_dir":  f"{ROOT}/datasets/lee_et_al_2020",
        "result_dir": f"{ROOT}/benchmark/precancell/per_sample/results/lee2020",
        "mtx_glob": "Exp.sample_*.mtx",
        "sample_regex": r"Exp\.sample_(.+)\.mtx$",
        "cells_fmt": "Exp.sample_{sid}.cells_order.txt",
        "cells_csv_fmt": "Cells.sample_{sid}.csv",
    },
    "moncada2020": {
        "split_dir": f"{ROOT}/datasets/moncada_et_al_2020/splits_moncada2020",
        "data_dir":  f"{ROOT}/datasets/moncada_et_al_2020",
        "result_dir": f"{ROOT}/benchmark/precancell/per_sample/results/moncada2020",
        "mtx_glob": "Exp.sample_*.mtx",
        "sample_regex": r"Exp\.sample_(.+)\.mtx$",
        "cells_fmt": "Exp.sample_{sid}.cells_order.txt",
        "cells_csv_fmt": "Cells.sample_{sid}.csv",
    },
    "olalekan2021": {
        "split_dir": f"{ROOT}/datasets/olalekan_2021/splits_olalekan2021",
        "data_dir":  f"{ROOT}/datasets/olalekan_2021",
        "result_dir": f"{ROOT}/benchmark/precancell/per_sample/results/olalekan2021",
        "mtx_glob": "Exp.sample_*.mtx",
        "sample_regex": r"Exp\.sample_(.+)\.mtx$",
        "cells_fmt": "Exp.sample_{sid}.cells_order.txt",
        "cells_csv_fmt": "Cells.sample_{sid}.csv",
    },
}

GENE_CANDIDATE_NAMES = {
    "Genes.txt", "genes.txt", "Gene.txt", "gene.txt"
}

def find_global_genes(data_dir: str):
    # Search recursively under original dataset folder, but skip splits_*
    candidates = []
    for root, dirs, files in os.walk(data_dir):
        if os.path.basename(root).startswith("splits_"):
            continue
        for f in files:
            if f in GENE_CANDIDATE_NAMES:
                p = os.path.join(root, f)
                try:
                    size = os.path.getsize(p)
                except OSError:
                    continue
                candidates.append((size, p))
    if not candidates:
        return None
    # pick the largest one; usually the real global gene list
    candidates.sort(reverse=True)
    return candidates[0][1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    split_dir = cfg["split_dir"]
    data_dir = cfg["data_dir"]
    rna_dir = os.path.join(split_dir, "rna")
    cells_csv_dir = os.path.join(split_dir, "cells_csv")
    result_dir = cfg["result_dir"]

    os.makedirs(result_dir, exist_ok=True)

    genes_path = find_global_genes(data_dir)
    if genes_path is None:
        raise SystemExit(f"[ERROR] Could not find global Genes.txt under {data_dir}")

    mtx_files = sorted(glob.glob(os.path.join(rna_dir, cfg["mtx_glob"])))
    if not mtx_files:
        raise SystemExit(f"[ERROR] No MTX files found in {rna_dir}")

    rows = []
    bad = []

    rx = re.compile(cfg["sample_regex"])

    for mtx in mtx_files:
        base = os.path.basename(mtx)
        m = rx.search(base)
        if not m:
            bad.append((base, "sample_id_parse_failed"))
            continue
        sid = m.group(1)

        cells_order = os.path.join(rna_dir, cfg["cells_fmt"].format(sid=sid))
        cells_csv = os.path.join(cells_csv_dir, cfg["cells_csv_fmt"].format(sid=sid))
        out_tsv = os.path.join(result_dir, f"{sid}.precancell.tsv")

        ok = True
        for p, label in [(mtx, "mtx"), (cells_order, "cells_order"), (cells_csv, "cells_csv"), (genes_path, "genes")]:
            if not os.path.exists(p):
                bad.append((sid, f"missing_{label}:{p}"))
                ok = False

        if ok:
            rows.append({
                "dataset": args.dataset,
                "sample": sid,
                "mtx": mtx,
                "genes": genes_path,
                "cells_order": cells_order,
                "cells_csv": cells_csv,
                "out_tsv": out_tsv,
            })

    manifest_dir = f"{ROOT}/benchmark/precancell/per_sample/manifests"
    os.makedirs(manifest_dir, exist_ok=True)
    manifest = os.path.join(manifest_dir, f"{args.dataset}.manifest.tsv")

    df = pd.DataFrame(rows).sort_values("sample")
    df.to_csv(manifest, sep="\t", index=False)

    print(f"[OK] wrote manifest: {manifest}")
    print(f"[OK] genes file: {genes_path}")
    print(f"[OK] rows: {len(df)}")

    if bad:
        print("\n[WARN] skipped items:")
        for x in bad:
            print(" ", x[0], "->", x[1])

    if not df.empty:
        print("\nFirst rows:")
        print(df.head().to_string(index=False))

if __name__ == "__main__":
    main()
