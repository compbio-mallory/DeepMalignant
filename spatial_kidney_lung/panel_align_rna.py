#!/usr/bin/env python3

import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.io import mmread

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")

for sample in (sys.argv[1],):
    print(f"\n========== {sample} ==========", flush=True)

    source = ROOT / "datasets/visium_r3q6" / sample / "copykat_input"

    dest = (ROOT / "gr_revision1/results/visium_r3q6" /
            sample / "deepmalignant_input")

    dest.mkdir(parents=True, exist_ok=True)

    original = (source / "barcodes.txt").read_text().splitlines()
    retained = (dest / "retained_barcodes.txt").read_text().splitlines()
    genes = (source / "genes.txt").read_text().splitlines()

    assert len(original) == len(set(original))
    assert len(retained) == len(set(retained))
    assert len(genes) == len(set(genes))

    positions = {b: i for i, b in enumerate(original)}
    missing = set(retained) - set(original)
    assert not missing, f"Missing barcodes: {list(missing)[:5]}"

    indices = [positions[b] for b in retained]

    # Original format: genes x spots
    mat = mmread(str(source / "counts.mtx.gz")).tocsr()
    assert mat.shape == (len(genes), len(original))

    # Align spots, then transpose: spots x genes.
    matched = mat[:, indices].T.tocsr()

    assert matched.shape == (len(retained), len(genes))
    assert np.all(matched.data >= 0)

    sp.save_npz(dest / "rna_counts_spots_x_genes.npz", matched)
    (dest / "rna_genes.txt").write_text("\n".join(genes) + "\n")
    (dest / "rna_barcodes.txt").write_text(
        "\n".join(retained) + "\n"
    )

    print("RNA dimensions:", matched.shape)
    print("Retained spots:", len(retained))
    print("Nonzero entries:", matched.nnz)
    print("Saved:", dest, flush=True)

print("\nRNA ALIGNMENT COMPLETED")
