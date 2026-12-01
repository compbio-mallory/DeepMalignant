#!/usr/bin/env python3
"""CRC Visium panel: precision / recall / F1 table and one 8-panel figure per section
(H&E, pathologist annotation, six methods), in the style of manuscript Figure 4.

Read-only on section outputs. Writes to results/visium_r3q6/crc_panel/figures_tables/.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

ROOT = Path(os.environ.get('DM_ROOT', '/gpfs/research/fangroup/pb25e/malignant'))
ST = ROOT / 'gr_revision1/results/visium_r3q6'
SPATIAL = ROOT / 'datasets/visium_r3q6/tls_kidney_lung/extracted/TLS_VISIUM_USZ/10x_Visium'
P = ST / 'tls_panel'
OUT = P / 'figures_tables'
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [('deepmalignant', 'DeepMalignant'), ('constant', 'DeepMalignant (constant edges)'),
           ('copykat', 'CopyKAT'), ('scmf', 'scMalignantFinder'), ('cancerfinder', 'Cancer-Finder'),
           ('precancell', 'PreCanCell')]
TUMOR, NORMAL, OTHER = '#ff7f0e', '#1f77b4', '#c8c8c8'


def prf(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return prec, rec, f1


elig = pd.read_csv(P / 'panel_eligibility.tsv', sep='\t')
elig = elig[elig.eligible].sort_values(['patient', 'section'])

rows, figs = [], []
for e in elig.itertuples():
    ev = (ST / 'crc_sn84_rep2' if e.already_run else ST / e.results_dir) / 'evaluation'
    if not (ev / 'all_predictions_with_pathology.tsv').is_file():
        print(f'SKIPPED {e.section}: no evaluation output')
        continue
    t = pd.read_csv(ev / 'all_predictions_with_pathology.tsv', sep='\t', index_col=0)
    t.index = t.index.astype(str)
    lab = pd.read_csv(ST / e.results_dir / 'pathologist_annotations.tsv', sep='\t').set_index('Barcode')
    lab.index = lab.index.astype(str)
    truth = lab.evaluation_label.map({'Tumor': 1, 'Normal': 0}).reindex(t.index)

    stats = {}
    for key, name in METHODS:
        use = truth.notna() & t[key].notna()
        y, p = truth[use].astype(int).values, t.loc[use, key].astype(int).values
        pr, rc, f1 = prf(y, p) if use.sum() else (np.nan, np.nan, np.nan)
        stats[key] = (pr, rc, f1)
        rows.append(dict(section=e.section, patient=e.patient, method=name, spots_evaluated=int(use.sum()),
                         tumor_spots=int(y.sum()) if use.sum() else 0, precision=pr, recall=rc, F1=f1))

    sp = SPATIAL / e.section / 'spatial'
    pos = pd.read_csv(sp / 'tissue_positions.csv')
    pos.columns = ['cell_name', 'in_tissue', 'array_row', 'array_col', 'pxl_row', 'pxl_col']
    pos = pos.set_index(pos.cell_name.astype(str)).reindex(t.index)
    x, yy = pos.pxl_col.values, pos.pxl_row.values
    dx, dy = max(np.nanmax(x) - np.nanmin(x), 1), max(np.nanmax(yy) - np.nanmin(yy), 1)
    xlim = (np.nanmin(x) - 0.04 * dx, np.nanmax(x) + 0.04 * dx)
    ylim = (np.nanmax(yy) + 0.04 * dy, np.nanmin(yy) - 0.04 * dy)

    # Figure height follows the tissue's aspect ratio so titles never overlap the panels above.
    panel_h = 4.2 * dy / dx
    fig, axes = plt.subplots(2, 4, figsize=(18, 2 * panel_h + 3.2))
    ax = axes.flat[0]
    img = plt.imread(sp / 'tissue_hires_image.png')
    scale = json.loads((sp / 'scalefactors_json.json').read_text())['tissue_hires_scalef']
    ax.imshow(img, extent=[0, img.shape[1] / scale, img.shape[0] / scale, 0])
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('(a) H&E\n', fontsize=11)

    panels = [('truth', '(b) Expert annotation', None)] + \
             [(k, f'({chr(99 + i)}) {n}', stats[k]) for i, (k, n) in enumerate(METHODS)]
    for ax, (key, title, st) in zip(axes.flat[1:], panels):
        v = truth if key == 'truth' else t[key]
        for mask, col, size in [(~v.isin([0, 1]).values, OTHER, 9), (v.eq(0).values, NORMAL, 11), (v.eq(1).values, TUMOR, 11)]:
            ax.scatter(x[mask], yy[mask], s=size, c=col, linewidths=0, rasterized=True)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect('equal'); ax.axis('off')
        if st is None:
            sub = ''
        elif np.isnan(st[2]):
            sub = '\nno confident calls on labelled spots'
        else:
            sub = f'\nPrecision {st[0]:.2f}   Recall {st[1]:.2f}   F1 {st[2]:.2f}'
        ax.set_title(title + sub, fontsize=11)
    fig.legend(handles=[Line2D([0], [0], ls='none', marker='o', mfc=c, mec='none', ms=9, label=l)
                        for c, l in [(TUMOR, 'Tumor'), (NORMAL, 'Normal'), (OTHER, 'Excluded / not called')]],
               loc='lower center', ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f'{e.cancer_type.capitalize()} cancer, {e.section}', fontsize=14)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97), h_pad=2.5)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{e.section}_8panel.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight')
    figs.append(fig)

with PdfPages(OUT / 'tls_panel_all_sections_8panel.pdf') as pdf:
    for fig in figs:
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

long = pd.DataFrame(rows)
long.to_csv(OUT / 'tls_panel_precision_recall_f1_long.tsv', sep='\t', index=False)
order = [n for _, n in METHODS]
wide = long.pivot_table(index=['patient', 'section'], columns='method', values=['precision', 'recall', 'F1'])
wide = wide.reorder_levels([1, 0], axis=1).reindex(columns=[(m, s) for m in order for s in ['precision', 'recall', 'F1']])
wide.to_csv(OUT / 'tls_panel_precision_recall_f1_wide.tsv', sep='\t')
med = long.groupby('method')[['precision', 'recall', 'F1']].median().reindex(order)
med.to_csv(OUT / 'tls_panel_median_by_method.tsv', sep='\t')

pd.set_option('display.width', 250)
f1 = long.pivot_table(index='section', columns='method', values='F1', dropna=False).reindex(columns=order)
print('=== F1 per section (each method on its own pathology-labelled spots) ===')
print(f1.round(3).to_string())
print('\n=== Median across', long.section.nunique(), 'sections ===')
print(med.round(3).to_string())
print('\nWritten to', OUT)
