#!/usr/bin/env python3
"""Add 95% and 98% malignant prevalence subsets (20 and 8 normal cells of 400).
Same sampling/graph policy as 01_prepare_prevalence.py; never overwrites existing runs."""

from pathlib import Path
import hashlib, json, shutil, sys
import numpy as np
import pandas as pd

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")
REV = ROOT / "gr_revision1"
BASE = REV / "results/gse185269"
OUT = REV / "results/sensitivity_gse185269/prevalence_v1"

NEW_LEVELS = [95, 98]
SEEDS = [1, 2, 3, 4, 5]
N = 400
EXPECTED = {450: "normal", 15: "clone1", 17: "clone2", 361: "clone3"}

sys.path.insert(0, str(ROOT))
from build_graph_inputs_v4_cnaedge_rawcos import build_knn_cna_edges


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    orig_graph = BASE / "graphs/GSE185269_RNAfeat_CNAedge_var002_k20_p4.npz"
    orig_cna = BASE / "inputs/GSE185269_CopyKAT_CNA_var002.csv"
    truth_source = REV / "data/orthogonal_validation/audit/GSE185269_eligible_843_cells.tsv"
    manifest_path = OUT / "manifests/run_manifest.tsv"

    with np.load(orig_graph, allow_pickle=True) as z:
        names = z["cell_names"].astype(str)
        features = z["rna_feat"].astype(np.float32)
        base_params = json.loads(str(z["params"].item()))

    cna = pd.read_csv(orig_cna, index_col=0)
    cna.index = cna.index.astype(str)
    assert features.shape == (1201, 1673) and cna.shape == (1201, 209)
    assert list(cna.index) == list(names)

    truth = pd.read_csv(truth_source, sep="\t")
    truth["cellid"] = truth["cellid"].astype(str)
    assert len(truth) == 843 and truth["cellid"].is_unique
    counts = truth["Clone_type"].value_counts(dropna=False)
    assert set(counts.to_list()) == set(EXPECTED)
    mapping = {raw: EXPECTED[int(c)] for raw, c in counts.items()}
    truth["dna_group"] = truth["Clone_type"].map(mapping)
    truth["is_malignant"] = (truth["dna_group"] != "normal").astype(int)
    truth_idx = truth.set_index("cellid", verify_integrity=True)

    normal_ids = truth.loc[truth.is_malignant == 0, "cellid"].to_numpy()
    tumor_ids = truth.loc[truth.is_malignant == 1, "cellid"].to_numpy()
    print(f"Malignant pool: {len(tumor_ids)}; normal pool: {len(normal_ids)}")
    global_pos = {c: i for i, c in enumerate(names)}

    old_manifest = pd.read_csv(manifest_path, sep="\t")
    rows, run_ids = [], []

    for pct in NEW_LEVELS:
        n_tumor = N * pct // 100
        n_normal = N - n_tumor
        for seed in SEEDS:
            run_id = f"p{pct:02d}_s{seed:02d}"
            if run_id in set(old_manifest["run_id"]):
                raise FileExistsError(f"{run_id} already in manifest")

            rng = np.random.default_rng(100000 * seed + pct)
            selected = set(rng.choice(tumor_ids, size=n_tumor, replace=False))
            selected.update(rng.choice(normal_ids, size=n_normal, replace=False))
            cell_ids = [c for c in names if c in selected]
            assert len(cell_ids) == N
            idx = np.array([global_pos[c] for c in cell_ids], dtype=int)

            C = cna.loc[cell_ids].to_numpy(dtype=np.float32)
            edges, weights = build_knn_cna_edges(
                C, k=20, power=4.0, symmetrize=True, coalesce="max", seed=0)
            assert edges.shape[0] == 2 and edges.shape[1] > 0
            assert np.isfinite(weights).all() and (edges >= 0).all() and (edges < N).all()

            p = json.loads(json.dumps(base_params))
            p.update(cells_csv_total=N, cells_used=N, dropped_missing_cna=0,
                     source_graph=str(orig_graph),
                     study="GSE185269_prevalence_v1_fixed_209_CNA_bins")

            npz_path = OUT / "inputs" / f"{run_id}.npz"
            cna_path = OUT / "inputs" / f"{run_id}.cna.csv"
            ids_path = OUT / "manifests" / f"{run_id}.cells.txt"
            truth_path = OUT / "truth" / f"{run_id}.truth.tsv"
            for path in (npz_path, cna_path, ids_path, truth_path):
                if path.exists():
                    raise FileExistsError(f"Refusing to overwrite: {path}")

            np.savez_compressed(
                npz_path, rna_feat=features[idx],
                edge_index=edges.astype(np.int64),
                edge_weight=weights.astype(np.float32),
                cell_names=np.array(cell_ids, dtype=object),
                params=json.dumps(p))
            cna.loc[cell_ids].rename_axis("cell_name").to_csv(cna_path)
            ids_path.write_text("\n".join(cell_ids) + "\n")
            run_truth = truth_idx.loc[cell_ids].reset_index()
            run_truth.to_csv(truth_path, sep="\t", index=False)

            cc = run_truth["dna_group"].value_counts()
            assert int(run_truth["is_malignant"].sum()) == n_tumor
            rec = dict(run_id=run_id, pct_malignant=pct, seed=seed, n_total=N,
                       n_malignant=n_tumor, n_normal=n_normal,
                       clone1=int(cc.get("clone1", 0)), clone2=int(cc.get("clone2", 0)),
                       clone3=int(cc.get("clone3", 0)), n_edges=edges.shape[1],
                       graph_sha256=sha256(npz_path), cna_sha256=sha256(cna_path))
            rows.append(rec)
            run_ids.append(run_id)
            print(f"{run_id}: {n_tumor} malignant, {n_normal} normal; "
                  f"clones={rec['clone1']},{rec['clone2']},{rec['clone3']}; "
                  f"edges={edges.shape[1]}")

    backup = OUT / "manifests/run_manifest.before_ext.tsv"
    if not backup.exists():
        shutil.copy2(manifest_path, backup)
    new_manifest = pd.concat([old_manifest, pd.DataFrame(rows)], ignore_index=True)
    assert new_manifest["run_id"].is_unique
    new_manifest.to_csv(manifest_path, sep="\t", index=False)

    (OUT / "run_ids_ext.txt").write_text("\n".join(run_ids) + "\n")
    (OUT / "manifests/experiment_metadata_ext.json").write_text(json.dumps({
        "levels_added": NEW_LEVELS, "seeds": SEEDS, "n_subset": N,
        "n_normal": {str(l): N - N * l // 100 for l in NEW_LEVELS},
        "note": "98% uses 392 of 393 malignant cells; replicates differ mainly in the 8 normal cells sampled"},
        indent=2) + "\n")
    print(f"\nPASS: added {len(rows)} runs; manifest now {len(new_manifest)} rows")
    print("Run IDs:", OUT / "run_ids_ext.txt")


if __name__ == "__main__":
    main()
