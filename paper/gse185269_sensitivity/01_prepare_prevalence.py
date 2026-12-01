#!/usr/bin/env python3
"""Create label-separated prevalence subsets and rebuilt CNA kNN graphs."""

from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
REV = ROOT / "gr_revision1"
BASE = REV / "results/gse185269"
OUT = REV / "results/sensitivity_gse185269/prevalence_v1"

LEVELS = [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90]
SEEDS = [1, 2, 3, 4, 5]
N = 400

# Previously validated DNA-derived population counts.
EXPECTED = {
    450: "normal",
    15: "clone1",
    17: "clone2",
    361: "clone3",
}

# Import the original graph builder without modifying it.
sys.path.insert(0, str(ROOT))
from build_graph_inputs_v4_cnaedge_rawcos import build_knn_cna_edges


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    orig_graph = (
        BASE / "graphs/"
        "GSE185269_RNAfeat_CNAedge_var002_k20_p4.npz"
    )
    orig_cna = (
        BASE / "inputs/GSE185269_CopyKAT_CNA_var002.csv"
    )
    truth_source = (
        REV / "data/orthogonal_validation/audit/"
        "GSE185269_eligible_843_cells.tsv"
    )

    for path in (orig_graph, orig_cna, truth_source):
        if not path.is_file():
            raise FileNotFoundError(path)

    # Existing label-free model features and graph.
    with np.load(orig_graph, allow_pickle=True) as z:
        names = z["cell_names"].astype(str)
        features = z["rna_feat"].astype(np.float32)
        ref_edges = z["edge_index"].copy()
        ref_weights = z["edge_weight"].copy()
        base_params = json.loads(str(z["params"].item()))

    cna = pd.read_csv(orig_cna, index_col=0)
    cna.index = cna.index.astype(str)

    # DNA labels are used ONLY by this sampling script
    # and subsequent evaluation.
    truth = pd.read_csv(truth_source, sep="\t")

    required = {"cellid", "Clone_type"}
    if not required.issubset(truth.columns):
        raise ValueError(
            f"Unexpected DNA audit columns: {truth.columns.tolist()}"
        )

    if truth["Clone_type"].isna().any() or truth["cellid"].isna().any():
        raise ValueError("Missing DNA labels or cell IDs")

    truth["cellid"] = truth["cellid"].astype(str)

    if len(truth) != 843 or truth["cellid"].duplicated().any():
        raise ValueError("Expected 843 unique DNA-labeled cells")

    if len(names) != 1201 or len(set(names)) != 1201:
        raise ValueError("Expected 1,201 unique graph cells")

    if features.shape != (1201, 1673):
        raise ValueError(f"Unexpected RNA features: {features.shape}")

    if cna.shape != (1201, 209):
        raise ValueError(f"Unexpected CNA shape: {cna.shape}")

    if list(cna.index) != list(names):
        raise ValueError("CNA and graph cell ordering mismatch")

    if not set(truth["cellid"]).issubset(set(names)):
        raise ValueError("DNA-labeled cells missing from graph")

    # Verify the previously established clone census.
    counts = truth["Clone_type"].value_counts(dropna=False)

    if len(counts) != 4 or set(counts.to_list()) != set(EXPECTED):
        raise ValueError(
            f"Unexpected clone census; inspect:\n{counts}"
        )

    mapping = {
        raw: EXPECTED[int(count)]
        for raw, count in counts.items()
    }

    truth["dna_group"] = truth["Clone_type"].map(mapping)
    truth["is_malignant"] = (
        truth["dna_group"] != "normal"
    ).astype(int)

    print("=== DNA-derived population mapping ===")
    for raw, count in counts.items():
        print(f"{raw!r}: {count} -> {mapping[raw]}")

    # Confirm we reproduce the original graph construction.
    print("\n=== Original graph reconstruction ===")

    all_edges, all_weights = build_knn_cna_edges(
        cna.to_numpy(dtype=np.float32),
        k=20,
        power=4.0,
        symmetrize=True,
        coalesce="max",
        seed=0,
    )

    if not np.array_equal(all_edges, ref_edges):
        raise RuntimeError(
            "Original graph edges do not reproduce. "
            "Stop and inspect the graph builder."
        )

    if not np.allclose(
        all_weights, ref_weights, rtol=1e-6, atol=1e-7
    ):
        raise RuntimeError(
            "Original edge weights do not reproduce."
        )

    print(
        f"PASS: {len(names)} cells; "
        f"{all_edges.shape[1]} matching edges."
    )

    for part in ("inputs", "truth", "manifests", "runs"):
        (OUT / part).mkdir(parents=True, exist_ok=True)

    truth_idx = truth.set_index("cellid", verify_integrity=True)

    normal_ids = truth.loc[
        truth.is_malignant == 0, "cellid"
    ].to_numpy()

    tumor_ids = truth.loc[
        truth.is_malignant == 1, "cellid"
    ].to_numpy()

    global_pos = {
        cell: i for i, cell in enumerate(names)
    }

    all_rows = []
    run_ids = []

    for pct in LEVELS:
        n_tumor = N * pct // 100
        n_normal = N - n_tumor

        for seed in SEEDS:
            run_id = f"p{pct:02d}_s{seed:02d}"

            rng = np.random.default_rng(
                100000 * seed + pct
            )

            # Sample malignant and normal populations
            # separately, without replacement.
            selected = set(
                rng.choice(
                    tumor_ids,
                    size=n_tumor,
                    replace=False
                )
            )

            selected.update(
                rng.choice(
                    normal_ids,
                    size=n_normal,
                    replace=False
                )
            )

            # Preserve original graph cell ordering.
            cell_ids = [
                cell for cell in names if cell in selected
            ]

            assert len(cell_ids) == N
            assert len(set(cell_ids)) == N

            idx = np.array([
                global_pos[cell] for cell in cell_ids
            ], dtype=int)

            C = cna.loc[cell_ids].to_numpy(
                dtype=np.float32
            )

            # Recompute the CNA graph on the subset.
            # Do NOT slice the original graph edges.
            edges, weights = build_knn_cna_edges(
                C,
                k=20,
                power=4.0,
                symmetrize=True,
                coalesce="max",
                seed=0,
            )

            assert edges.shape[0] == 2
            assert edges.shape[1] > 0
            assert np.isfinite(weights).all()
            assert (edges >= 0).all()
            assert (edges < N).all()

            p = json.loads(json.dumps(base_params))
            p["cells_csv_total"] = N
            p["cells_used"] = N
            p["dropped_missing_cna"] = 0
            p["source_graph"] = str(orig_graph)
            p["study"] = (
                "GSE185269_prevalence_v1_fixed_209_CNA_bins"
            )

            npz_path = (
                OUT / "inputs" / f"{run_id}.npz"
            )
            cna_path = (
                OUT / "inputs" / f"{run_id}.cna.csv"
            )
            ids_path = (
                OUT / "manifests" / f"{run_id}.cells.txt"
            )
            truth_path = (
                OUT / "truth" / f"{run_id}.truth.tsv"
            )

            # Never overwrite previous experimental data.
            for path in (
                npz_path, cna_path, ids_path, truth_path
            ):
                if path.exists():
                    raise FileExistsError(
                        f"Refusing to overwrite: {path}"
                    )

            # MODEL INPUT: contains no DNA annotations.
            np.savez_compressed(
                npz_path,
                rna_feat=features[idx],
                edge_index=edges.astype(np.int64),
                edge_weight=weights.astype(np.float32),
                cell_names=np.array(
                    cell_ids, dtype=object
                ),
                params=json.dumps(p),
            )

            cna.loc[cell_ids].rename_axis(
                "cell_name"
            ).to_csv(cna_path)

            ids_path.write_text(
                "\n".join(cell_ids) + "\n"
            )

            # TRUTH: stored separately for evaluation only.
            run_truth = (
                truth_idx.loc[cell_ids].reset_index()
            )
            run_truth.to_csv(
                truth_path, sep="\t", index=False
            )

            clone_counts = (
                run_truth["dna_group"].value_counts()
            )

            assert (
                int(run_truth["is_malignant"].sum())
                == n_tumor
            )

            record = {
                "run_id": run_id,
                "pct_malignant": pct,
                "seed": seed,
                "n_total": N,
                "n_malignant": n_tumor,
                "n_normal": n_normal,
                "clone1": int(
                    clone_counts.get("clone1", 0)
                ),
                "clone2": int(
                    clone_counts.get("clone2", 0)
                ),
                "clone3": int(
                    clone_counts.get("clone3", 0)
                ),
                "n_edges": edges.shape[1],
                "graph_sha256": sha256(npz_path),
                "cna_sha256": sha256(cna_path),
            }

            all_rows.append(record)
            run_ids.append(run_id)

            print(
                f"{run_id}: "
                f"{n_tumor} malignant, "
                f"{n_normal} normal; "
                f"clones="
                f"{record['clone1']},"
                f"{record['clone2']},"
                f"{record['clone3']}; "
                f"edges={edges.shape[1]}"
            )

    pd.DataFrame(all_rows).to_csv(
        OUT / "manifests/run_manifest.tsv",
        sep="\t",
        index=False,
    )

    (OUT / "run_ids.txt").write_text(
        "\n".join(run_ids) + "\n"
    )

    metadata = {
        "source_graph": str(orig_graph),
        "source_graph_sha256": sha256(orig_graph),
        "source_cna": str(orig_cna),
        "source_cna_sha256": sha256(orig_cna),
        "dna_truth_source": str(truth_source),
        "dna_truth_sha256": sha256(truth_source),
        "n_subset": N,
        "levels": LEVELS,
        "seeds": SEEDS,
        "feature_policy": (
            "Fixed 1673 RNA features and 209 CNA bins"
        ),
        "graph_policy": (
            "Recomputed k20 cosine similarity power4 "
            "within each 400-cell subset"
        ),
        "labels_used_only_for": (
            "Sampling proportions and evaluation"
        ),
    }

    (OUT / "manifests/experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    print(
        f"\nPASS: created {len(all_rows)} "
        f"subset graphs in {OUT}"
    )


if __name__ == "__main__":
    main()
