#!/usr/bin/env python3
"""CNA-only arm: PCA(50) of the CopyKAT CNA matrix -> kNN(30) -> Leiden(res 2.0), seeds 42-46.
Same clustering code as arms/03_cna_only_arm.py; outputs are written in the trainer's
labels/latent format so that the v2 tied caller provides the readout for every arm."""
import importlib.util, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
sys.path.insert(0, str(Path(__file__).parent))
from common_v2 import BASE, V2, ARMS

spec = importlib.util.spec_from_file_location(
    "cna_arm", str(BASE.parents[1] / "scripts/sensitivity_gse185269/arms/03_cna_only_arm.py"))
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)

ARMS.mkdir(parents=True, exist_ok=True)
names = [l.strip() for l in (V2 / "seed_42/run.cells.txt").read_text().splitlines() if l.strip()]
assert len(names) == 1201
MATS = {"var002": BASE / "inputs/GSE185269_CopyKAT_CNA_var002.csv",
        "allbins": BASE / "inputs/GSE185269_CopyKAT_CNA_cells_by_bins.csv"}
for tag, path in MATS.items():
    X = old.load_matrix(path, names)
    n_pcs = min(50, X.shape[1] - 1, X.shape[0] - 1)
    Z = PCA(n_components=n_pcs, random_state=0).fit_transform(X).astype(np.float32)
    print(f"{tag}: {X.shape[1]} segments -> {n_pcs} PCs")
    for seed in [42, 43, 44, 45, 46]:
        cl = old.leiden(Z, seed, 30, 2.0)
        pfx = ARMS / f"arm_cnaonly_{tag}_s{seed}"
        Path(f"{pfx}.cells.txt").write_text("\n".join(names) + "\n")
        np.savetxt(f"{pfx}.labels.tsv", cl, fmt="%d")
        np.savetxt(f"{pfx}.latent.tsv", Z, delimiter="\t")
        print(f"  seed {seed}: {len(np.unique(cl))} clusters -> {pfx.name}")
