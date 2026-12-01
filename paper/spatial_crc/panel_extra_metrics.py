#!/usr/bin/env python3
"""Extra pre-specified metrics for one panel section, run after panel_evaluate_and_plot.py:
  1. "all spots tumor" baseline (PROTOCOL.md);
  2. secondary label set (Amendment 1): Tumor = "tumor", Normal = labels starting
     "stroma_fibroblastic", all else Excluded (the original SN84 Rep2 rule).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(os.environ.get('DM_ROOT', '/gpfs/research/fangroup/pb25e/malignant'))
sample = sys.argv[1]
OUT = ROOT / 'gr_revision1/results/visium_r3q6' / sample / 'evaluation'
t = pd.read_csv(OUT / 'all_predictions_with_pathology.tsv', sep='\t', index_col=0)
METHODS = ['deepmalignant', 'constant', 'copykat', 'scmf', 'cancerfinder', 'precancell']

raw = t['Pathologist Annotation'].astype(str).str.strip()
t['truth_secondary'] = np.where(raw.eq('tumor'), 1.0,
                                np.where(raw.str.startswith('stroma_fibroblastic'), 0.0, np.nan))


def score(y, p):
    return {'n': int(len(y)), 'n_tumor': int(y.sum()), 'precision': precision_score(y, p, zero_division=0),
            'recall': recall_score(y, p, zero_division=0), 'F1': f1_score(y, p, zero_division=0),
            'balanced_accuracy': balanced_accuracy_score(y, p) if y.nunique() == 2 else np.nan}


rows = []
for labelset, col in [('primary', 'truth'), ('secondary', 'truth_secondary')]:
    ok = t[col].notna()
    y = t.loc[ok, col].astype(int)
    rows.append({'sample': sample, 'label_set': labelset, 'method': 'all_tumor_baseline',
                 **score(y, pd.Series(1, index=y.index))})
    if labelset == 'secondary':
        for m in METHODS:
            use = ok & t[m].notna()
            if use.sum() == 0 or t.loc[use, col].nunique() < 2:
                rows.append({'sample': sample, 'label_set': labelset, 'method': m, 'n': int(use.sum())})
                continue
            rows.append({'sample': sample, 'label_set': labelset, 'method': m,
                         **score(t.loc[use, col].astype(int), t.loc[use, m].astype(int))})
res = pd.DataFrame(rows)
res.to_csv(OUT / 'performance_metrics_extra.tsv', sep='\t', index=False)
print(res.round(4).to_string(index=False))
