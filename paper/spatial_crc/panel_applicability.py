#!/usr/bin/env python3
"""Label-free applicability check for one CRC panel section (PROTOCOL.md, fixed thresholds).

Reads ONLY DeepMalignant outputs and raw counts; never reads pathology labels.
Appends one row to predictions_before_evaluation.tsv (append-only, file-locked).
"""
import fcntl
import gzip
import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread

DEPTH_MAX = 0.5      # pass if |Spearman(burden, log10 UMI)| < 0.5
SPREAD_MIN = 0.15    # pass if (max - min) / median of cluster burden >= 0.15

ROOT = Path(os.environ.get('DM_ROOT', '/gpfs/research/fangroup/pb25e/malignant'))
ST = ROOT / 'gr_revision1/results/visium_r3q6'
PRED = ST / 'crc_panel/predictions_before_evaluation.tsv'
sample = sys.argv[1]
base = ST / sample

pc_path = base / 'deepmalignant/run_public_gmm.per_cell.tsv'
pc = pd.read_csv(pc_path, sep='\t')
assert {'cell_name', 'cluster', 'cna_burden'} <= set(pc.columns), pc.columns.tolist()
pc['cell_name'] = pc['cell_name'].astype(str)

cells = pd.read_csv(base / 'graph_inputs/Cells.csv')['cell_name'].astype(str).tolist()
genes = (base / 'graph_inputs/Genes.txt').read_text().splitlines()
with gzip.open(base / 'graph_inputs/GeneExpression.mtx.gz', 'rb') as f:
    m = mmread(f).tocsc()
if m.shape == (len(genes), len(cells)):
    umi = np.asarray(m.sum(axis=0)).ravel()
elif m.shape == (len(cells), len(genes)):
    umi = np.asarray(m.sum(axis=1)).ravel()
else:
    raise SystemExit(f'unexpected matrix shape {m.shape}')
assert np.allclose(m.data, np.round(m.data)), 'graph_inputs matrix is not raw counts'
umi = pd.Series(umi, index=cells)
assert set(pc.cell_name) <= set(umi.index), 'per_cell spots missing from graph inputs'

b = pc.cna_burden.to_numpy(float)
logu = np.log10(umi.loc[pc.cell_name].to_numpy(float) + 1)
rho = float(pd.Series(b).rank().corr(pd.Series(logu).rank()))
cl = pc.groupby('cluster').cna_burden.median()
spread = float((cl.max() - cl.min()) / cl.median())
pass_depth, pass_spread = abs(rho) < DEPTH_MAX, spread >= SPREAD_MIN

row = {
    'sample': sample,
    'recorded_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    'n_spots': len(pc), 'n_clusters': int(cl.size),
    'spearman_burden_logUMI': round(rho, 4), 'cluster_burden_spread': round(spread, 4),
    'pass_depth': pass_depth, 'pass_spread': pass_spread,
    'predicted_applicable': bool(pass_depth and pass_spread),
    'per_cell_sha256': hashlib.sha256(pc_path.read_bytes()).hexdigest(),
}
PRED.parent.mkdir(parents=True, exist_ok=True)
with open(PRED, 'a') as fh:
    fcntl.flock(fh, fcntl.LOCK_EX)
    if fh.tell() == 0:
        fh.write('\t'.join(row) + '\n')
    fh.write('\t'.join(str(v) for v in row.values()) + '\n')
    fcntl.flock(fh, fcntl.LOCK_UN)
print(row)
