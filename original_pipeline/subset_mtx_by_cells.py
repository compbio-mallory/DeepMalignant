#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.io import mmread, mmwrite


def read_cells_csv_order(cells_csv: str) -> list[str]:
    # order in Cells.csv must match MTX column order (typical for these datasets)
    out = []
    with open(cells_csv, "r", newline="") as f:
        r = csv.DictReader(f)
        if "cell_name" not in r.fieldnames:
            raise ValueError(f"{cells_csv} missing 'cell_name' column. Found: {r.fieldnames}")
        for row in r:
            out.append(row["cell_name"])
    return out


def read_cell_list(path: str) -> list[str]:
    out = []
    with open(path, "r") as f:
        for line in f:
            x = line.strip()
            if x:
                out.append(x)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mtx", required=True, help="Full MatrixMarket .mtx")
    ap.add_argument("--cells_csv_all", required=True, help="Full Cells.csv (defines MTX column order)")
    ap.add_argument("--cell_list", required=True, help="One cell_name per line; subset to these")
    ap.add_argument("--out_mtx", required=True, help="Output MatrixMarket .mtx (subset columns)")
    ap.add_argument("--out_cell_order_txt", required=True, help="Output cell order used (one per line)")
    args = ap.parse_args()

    full_cells = read_cells_csv_order(args.cells_csv_all)
    idx_map = {c: i for i, c in enumerate(full_cells)}

    want = read_cell_list(args.cell_list)
    missing = [c for c in want if c not in idx_map]
    if missing:
        raise ValueError(f"{len(missing)} cells from --cell_list not found in Cells.csv_all. Example: {missing[:5]}")

    col_idx = np.array([idx_map[c] for c in want], dtype=np.int64)

    X = mmread(args.mtx)
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    else:
        X = X.tocsr()

    # Expect X is (G, N_all) for your dataset (it is: 22276 x 16537)
    G, N = X.shape
    if N != len(full_cells):
        raise ValueError(f"MTX columns (N={N}) != Cells.csv_all rows (N={len(full_cells)}). Not safe to subset.")

    Xs = X[:, col_idx]
    Path(args.out_mtx).parent.mkdir(parents=True, exist_ok=True)
    mmwrite(args.out_mtx, Xs)

    with open(args.out_cell_order_txt, "w") as f:
        for c in want:
            f.write(c + "\n")


if __name__ == "__main__":
    main()