#!/usr/bin/env python3
"""Pre-registration step for the kidney/lung Visium panel (Zenodo 14620362; labels only).

One label rule for every sample, applied to the expert spot annotation in the
h5ad 'ground_truth' column:
  TUM -> Tumor;  NOR, TLS, INFL, LN -> Normal (non-neoplastic);  UNASSIGNED -> Excluded.
The label universe is the Space Ranger filtered barcodes (the spots the pipeline uses);
filtered spots absent from the h5ad are treated as UNASSIGNED.
Eligible = >= 50 Tumor and >= 50 Normal. Writes <results>/tls_<sample>/pathologist_annotations.tsv.
"""
import os
from pathlib import Path

import anndata as ad
import pandas as pd

ROOT = Path(os.environ.get('DM_ROOT', '/gpfs/research/fangroup/pb25e/malignant'))
DATA = ROOT / 'datasets/visium_r3q6/tls_kidney_lung/extracted/TLS_VISIUM_USZ'
ST = ROOT / 'gr_revision1/results/visium_r3q6'
PANEL = ST / 'tls_panel'
PANEL.mkdir(parents=True, exist_ok=True)
MIN_EACH = 50
RULE = {'TUM': 'Tumor', 'NOR': 'Normal', 'TLS': 'Normal', 'INFL': 'Normal', 'LN': 'Normal', 'UNASSIGNED': 'Excluded'}
CANCER = {'KC': 'kidney', 'LC': 'lung'}

rows, mapping = [], []
for f in sorted((DATA / 'h5ad_preprocessed').glob('*.h5ad')):
    s = f.stem
    a = ad.read_h5ad(f, backed='r')
    gt = pd.Series(a.obs['ground_truth'].astype(str).values, index=a.obs_names.astype(str))
    unknown = set(gt.unique()) - set(RULE)
    assert not unknown, f'{s}: labels without a rule: {unknown}'
    bcs = pd.read_csv(DATA / '10x_Visium' / s / 'filtered_feature_bc_matrix/barcodes.tsv.gz',
                      header=None)[0].astype(str)
    lab = gt.reindex(bcs.values).fillna('UNASSIGNED')
    out = pd.DataFrame({'Barcode': bcs.values, 'Pathologist Annotation': lab.values,
                        'evaluation_label': lab.map(RULE).values})
    n = out.evaluation_label.value_counts()
    nt, nn = int(n.get('Tumor', 0)), int(n.get('Normal', 0))
    slug = 'tls_' + s.lower()
    rows.append(dict(section=s, patient=s, results_dir=slug, n_annotated=len(out), n_Tumor=nt, n_Normal=nn,
                     n_Excluded=int(n.get('Excluded', 0)),
                     tumor_fraction_of_evaluable=round(nt / max(nt + nn, 1), 3),
                     eligible=nt >= MIN_EACH and nn >= MIN_EACH, already_run=False,
                     cancer_type=CANCER[s[:2]], filtered_spots_missing_in_h5ad=int((~bcs.isin(gt.index)).sum()),
                     h5ad_spots_not_in_filtered=int((~gt.index.isin(bcs)).sum())))
    mapping += [dict(section=s, annotation=k, evaluation_label=RULE[k], n=int(v))
                for k, v in lab.value_counts().items()]
    if rows[-1]['eligible']:
        (ST / slug).mkdir(parents=True, exist_ok=True)
        out.to_csv(ST / slug / 'pathologist_annotations.tsv', sep='\t', index=False)

tab = pd.DataFrame(rows)
tab.to_csv(PANEL / 'panel_eligibility.tsv', sep='\t', index=False)
pd.DataFrame(mapping).to_csv(PANEL / 'label_mapping_used.tsv', sep='\t', index=False)
pd.set_option('display.width', 250)
print(tab.to_string(index=False))
print(f'\neligible: {int(tab.eligible.sum())} of {len(tab)}; written to {PANEL}')
