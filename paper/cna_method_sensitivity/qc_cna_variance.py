import gc
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(
    "/gpfs/research/fangroup/pb25e/malignant/gr_revision1"
)

BASE = ROOT / "results/sensitivity_cna_methods/gse185269"

files = {
    "CopyKAT":
        ROOT / "results/gse185269/inputs/"
        "GSE185269_CopyKAT_CNA_cells_by_bins.csv",

    "infercna":
        BASE / "infercna/GSE185269_infercna_CNA_clean.csv",

    "inferCNVpy":
        BASE / "infercnvpy/"
        "GSE185269_infercnvpy_CNA_cells_by_bins.csv"
}

target = pd.read_csv(
    ROOT / "results/gse185269/inputs/"
    "GSE185269_CopyKAT_CNA_cells_by_bins.csv",
    usecols=[0]
).iloc[:, 0].astype(str).tolist()

rows = []

for method, path in files.items():

    print(f"\n=== {method} ===", flush=True)

    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df = df.astype(np.float32)

    assert df.index.is_unique
    assert set(df.index) == set(target)
    df = df.loc[target]

    X = df.to_numpy(dtype=np.float32, copy=False)
    assert np.isfinite(X).all()

    variance = np.var(X, axis=0, dtype=np.float64)

    print("Cells:", X.shape[0])
    print("Features:", X.shape[1])
    print("Value range:", float(X.min()), float(X.max()))

    for q in [0, 25, 50, 75, 90, 95, 99, 100]:
        print(
            f"Variance P{q}:",
            float(np.percentile(variance, q))
        )

    for threshold in [0, 0.001, 0.005, 0.01, 0.02, 0.05]:
        n = int(np.sum(variance >= threshold))
        print(f"Variance >= {threshold}: {n}")

        rows.append({
            "method": method,
            "threshold": threshold,
            "n_features": n,
            "total_features": X.shape[1]
        })

    del df, X, variance
    gc.collect()

out = BASE / "qc/cna_variance_thresholds.tsv"

pd.DataFrame(rows).to_csv(
    out, sep="\t", index=False
)

print("\nSaved:", out)
