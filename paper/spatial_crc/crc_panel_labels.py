#!/usr/bin/env python3
"""Pre-registration step for the CRC Visium panel (labels only; no method output is read).
Applies ONE label mapping to every section, counts Tumor/Normal spots, decides eligibility
(>= MIN_EACH tumor and >= MIN_EACH normal), and writes pathologist_annotations.tsv per
eligible section in the same format as crc_sn84_rep2.
"""
import os
import glob
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get('DM_ROOT', '/gpfs/research/fangroup/pb25e/malignant'))
ANN = ROOT / 'datasets/visium_r3q6/crc_annotated/extracted/annotations/Pathology_SpotAnnotations'
ST = ROOT / 'gr_revision1/results/visium_r3q6'
PANEL = ST / 'crc_panel'
PANEL.mkdir(parents=True, exist_ok=True)
MIN_EACH = 50


def map_label(x):
    """Pure tumor -> Tumor; tumor mixtures, 'exclude', missing -> Excluded; all other
    (non-neoplastic) tissue categories -> Normal."""
    if pd.isna(x):
        return 'Excluded'
    s = str(x).strip().lower()
    if s == 'tumor':
        return 'Tumor'
    if s.startswith('tumor') or s == 'exclude':
        return 'Excluded'
    return 'Normal'


rows, mapping = [], []
for f in sorted(glob.glob(str(ANN / 'Pathologist_Annotations_*.csv'))):
    name = Path(f).stem.replace('Pathologist_Annotations_', '')
    df = pd.read_csv(f)
    lab_col = [c for c in df.columns if c != 'Barcode'][0]
    out = pd.DataFrame({'Barcode': df['Barcode'].astype(str),
                        'Pathologist Annotation': df[lab_col],
                        'evaluation_label': df[lab_col].map(map_label)})
    n = out.evaluation_label.value_counts()
    nt, nn = int(n.get('Tumor', 0)), int(n.get('Normal', 0))
    eligible = nt >= MIN_EACH and nn >= MIN_EACH
    patient = name.split('_')[1]
    slug = 'crc_' + name.lower()
    rows.append({'section': name, 'patient': patient, 'results_dir': slug, 'n_annotated': len(out),
                 'n_Tumor': nt, 'n_Normal': nn, 'n_Excluded': int(n.get('Excluded', 0)),
                 'tumor_fraction_of_evaluable': round(nt / max(nt + nn, 1), 3),
                 'eligible': eligible, 'already_run': name == 'SN84_A120838_Rep2'})
    mapping += [{'section': name, 'annotation': a, 'evaluation_label': map_label(a), 'n': int(k)}
                for a, k in out['Pathologist Annotation'].value_counts(dropna=False).items()]
    if eligible:
        d = ST / slug
        d.mkdir(parents=True, exist_ok=True)
        out.to_csv(d / 'pathologist_annotations.tsv', sep='\t', index=False)

tab = pd.DataFrame(rows)
tab.to_csv(PANEL / 'panel_eligibility.tsv', sep='\t', index=False)
pd.DataFrame(mapping).to_csv(PANEL / 'label_mapping_used.tsv', sep='\t', index=False)
print(tab.to_string(index=False))
print(f'\neligible sections: {int(tab.eligible.sum())} from {tab[tab.eligible].patient.nunique()} patients')
print(f'written to {PANEL}')
