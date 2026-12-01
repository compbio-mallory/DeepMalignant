#!/usr/bin/env python3
"""
Step 1 of the k x p sensitivity sweep (Gao et al. DCIS1, TNBC1-3).

Only the CNA graph changes between grid points. RNA features and cell order are
taken unchanged from the locked input NPZ that the five-seed runs used, so any
difference in results comes from k and p alone.

Before writing the grid, it rebuilds the graph with the locked NPZ's own k and p
and checks that the edges match the locked graph exactly.

Run from /gpfs/research/fangroup/pb25e/malignant :
    python gr_revision1/scripts/sensitivity_k_p_gao/01_build_graphs.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
sys.path.insert(0, str(ROOT / "gr_revision1/external/DeepMalignant_github"))
from build_graph_inputs import build_knn_cna_edges  # noqa: E402

SAMPLES = ["DCIS1", "TNBC1", "TNBC2", "TNBC3"]
K_GRID = [5, 10, 20, 30, 50]
P_GRID = [1, 2, 4, 6, 8]
DEFAULT_K, DEFAULT_P = 20, 4

SRC_NPZ = ROOT / "results/autocall2_locked_v1/gao2021/per_sample/sample_{sid}/inputs.npz"
CNA_CSV = ROOT / "datasets/gao_et_al_2021/splits_gao2021/cna/CNA.sample_{sid}.csv"
OUT = ROOT / "gr_revision1/results/sensitivity_k_p_gao/graphs"


def load_params(d):
    p = d["params"]
    if isinstance(p, np.ndarray) and p.shape == ():
        p = p.item()
    if isinstance(p, bytes):
        p = p.decode()
    return json.loads(str(p))


def main():
    stats = []
    for sid in SAMPLES:
        src = Path(str(SRC_NPZ).format(sid=sid))
        d = np.load(src, allow_pickle=True)
        rna = d["rna_feat"] if "rna_feat" in d.files else d["x"]
        cell_names = d["cell_names"].astype(str)
        edge_params = load_params(d)["edges"]
        print(f"\n[{sid}] locked NPZ: {src}")
        print(f"[{sid}] locked edge params: {edge_params}")
        print(f"[{sid}] cells={len(cell_names)} rna_feat={rna.shape}")

        cna = pd.read_csv(Path(str(CNA_CSV).format(sid=sid)), index_col=0)
        cna.index = cna.index.astype(str)
        X = cna.loc[cell_names].to_numpy(dtype=np.float32, copy=True)

        sym = bool(edge_params.get("symmetrize", True))
        coal = edge_params.get("coalesce", "max")

        # --- verification: locked k/p must reproduce the locked graph ---
        ei, ew = build_knn_cna_edges(X, k=int(edge_params["k"]), power=float(edge_params["power"]),
                                     symmetrize=sym, coalesce=coal)
        same = (ei.shape == d["edge_index"].shape and np.array_equal(ei, d["edge_index"])
                and np.allclose(ew, d["edge_weight"], atol=1e-6))
        if not same:
            sys.exit(f"[{sid}][ERROR] rebuilt graph does not match the locked NPZ. "
                     f"The locked graph was probably built from a different CNA file. Stopping.")
        print(f"[{sid}] verification OK: rebuilt graph == locked graph ({ei.shape[1]} edges)")
        if (int(edge_params["k"]), float(edge_params["power"])) != (DEFAULT_K, float(DEFAULT_P)):
            print(f"[{sid}][WARN] locked graph uses k={edge_params['k']} p={edge_params['power']}, "
                  f"not k={DEFAULT_K} p={DEFAULT_P}. Update DEFAULT_* in all three scripts.")

        # --- grid ---
        (OUT / sid).mkdir(parents=True, exist_ok=True)
        for k in K_GRID:
            for p in P_GRID:
                ei, ew = build_knn_cna_edges(X, k=k, power=float(p), symmetrize=sym, coalesce=coal)
                params = {"edges": {**edge_params, "k": k, "power": float(p)},
                          "source_npz": str(src), "sweep": "sensitivity_k_p"}
                np.savez_compressed(OUT / sid / f"k{k}_p{p}.npz",
                                    rna_feat=rna, edge_index=ei.astype(np.int64),
                                    edge_weight=ew.astype(np.float32),
                                    cell_names=d["cell_names"], params=json.dumps(params))
                stats.append(dict(sample=sid, k=k, p=p, n_edges=ei.shape[1],
                                  mean_degree=ei.shape[1] / len(cell_names),
                                  w_mean=float(ew.mean()), w_median=float(np.median(ew)),
                                  w_min=float(ew.min())))
                print(f"[{sid}] k={k:>2} p={p}: edges={ei.shape[1]} "
                      f"w_mean={ew.mean():.3f} w_min={ew.min():.3f}")

    pd.DataFrame(stats).to_csv(OUT / "graph_stats.csv", index=False)
    print(f"\n[DONE] {len(stats)} graphs in {OUT}")


if __name__ == "__main__":
    main()
