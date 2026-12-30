#!/usr/bin/env python3
"""Redraw DeepMalignant v2 / constant-edge panels (seed 42) at exactly the scale of panels C-F.
Rebuilds the same 2x4 figure as {crc,tls}_panel/panel_figures_and_table.py, swaps in the v2 calls,
then crops the two panels (no title) so they drop into the Illustrator files."""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

ROOT = Path('/gpfs/research/fangroup/pb25e/malignant')
ST = ROOT / 'gr_revision1/results/visium_r3q6'
V2 = ROOT / 'gr_revision1/results/visium_v2'
OUT = V2 / 'plots_matching_CF'; OUT.mkdir(parents=True, exist_ok=True)
TAG, SEED = 'autocall2_centerNone_v1', os.environ.get('SEED', '42')
TUMOR, NORMAL, OTHER = '#ff7f0e', '#1f77b4', '#c8c8c8'
PANELS = {'crc_panel': (ROOT / 'datasets/visium_r3q6/crc_annotated/extracted/sample', 'tissue_positions_list.csv'),
          'tls_panel': (ROOT / 'datasets/visium_r3q6/tls_kidney_lung/extracted/TLS_VISIUM_USZ/10x_Visium', 'tissue_positions.csv')}
COLS = ['cell_name', 'in_tissue', 'array_row', 'array_col', 'pxl_row', 'pxl_col']

def calls(d):
    pc = pd.read_csv(d / f'run.{TAG}.per_cell.tsv', sep='\t')
    tum = {int(x) for x in (d / f'run.{TAG}.tumor_clusters.txt').read_text().split()}
    return pd.Series(pc['cluster'].isin(tum).astype(int).values, index=pc['cell_name'].astype(str))

def prf(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)

rows = []
for pname, (spatial, posfile) in PANELS.items():
    elig = pd.read_csv(ST / pname / 'panel_eligibility.tsv', sep='\t')
    for e in elig[elig.eligible].sort_values(['patient', 'section']).itertuples():
        ev = (ST / 'crc_sn84_rep2' if getattr(e, 'already_run', False) else ST / e.results_dir) / 'evaluation'
        if not (ev / 'all_predictions_with_pathology.tsv').is_file() or not (V2 / 'v2' / e.results_dir).is_dir():
            print(f'SKIPPED {e.section} ({e.results_dir}): no evaluation or no v2 run'); continue
        t = pd.read_csv(ev / 'all_predictions_with_pathology.tsv', sep='\t', index_col=0); t.index = t.index.astype(str)
        lab = pd.read_csv(ST / e.results_dir / 'pathologist_annotations.tsv', sep='\t').set_index('Barcode')
        lab.index = lab.index.astype(str)
        truth = lab.evaluation_label.map({'Tumor': 1, 'Normal': 0}).reindex(t.index)
        for key, variant in [('deepmalignant', 'v2'), ('constant', 'v2const')]:
            c = calls(V2 / variant / e.results_dir / f'seed_{SEED}')
            ov = t.index.isin(c.index).mean()
            if ov < 0.9: raise SystemExit(f'{e.section}/{key}: only {ov:.0%} barcode overlap, e.g. {list(c.index[:2])} vs {list(t.index[:2])}')
            t[key] = c.reindex(t.index)
        sp = spatial / e.section / 'spatial'
        pos = pd.read_csv(sp / posfile, header=None if posfile.endswith('list.csv') else 0); pos.columns = COLS
        pos = pos.set_index(pos.cell_name.astype(str)).reindex(t.index)
        x, yy = pos.pxl_col.values, pos.pxl_row.values
        dx, dy = max(np.nanmax(x) - np.nanmin(x), 1), max(np.nanmax(yy) - np.nanmin(yy), 1)
        xlim = (np.nanmin(x) - 0.04 * dx, np.nanmax(x) + 0.04 * dx); ylim = (np.nanmax(yy) + 0.04 * dy, np.nanmin(yy) - 0.04 * dy)
        panel_h = 4.2 * dy / dx
        fig, axes = plt.subplots(2, 4, figsize=(18, 2 * panel_h + 3.2))
        for ax in axes.flat:  # same titles/limits as the original so tight_layout gives identical axes sizes
            ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect('equal'); ax.axis('off'); ax.set_title('x\nPrecision 0.00   Recall 0.00   F1 0.00', fontsize=11)
        axes.flat[0].set_title('(a) H&E\n', fontsize=11); axes.flat[1].set_title('(b) annotation', fontsize=11)
        fig.suptitle('title', fontsize=14); fig.tight_layout(rect=(0, 0.03, 1, 0.97), h_pad=2.5)
        for ax, key in [(axes.flat[2], 'deepmalignant'), (axes.flat[3], 'constant')]:
            v = t[key]
            for mask, col, size in [(~v.isin([0, 1]).values, OTHER, 9), (v.eq(0).values, NORMAL, 11), (v.eq(1).values, TUMOR, 11)]:
                ax.scatter(x[mask], yy[mask], s=size, c=col, linewidths=0, rasterized=True)
            use = truth.notna() & v.notna(); pr, rc, f1 = prf(truth[use].astype(int).values, v[use].astype(int).values)
            title = f'Precision {pr:.2f}   Recall {rc:.2f}   F1 {f1:.2f}'
            rows.append(dict(section=e.section, panel=key, spots_evaluated=int(use.sum()), precision=pr, recall=rc, F1=f1, title=title))
            ax.set_title('')
        fig.canvas.draw()
        for ax, key in [(axes.flat[2], 'deepmalignant'), (axes.flat[3], 'constant')]:
            bb = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
            for ext in ('png', 'pdf'):
                fig.savefig(OUT / f'{e.section}_{key}_seed{SEED}.{ext}', dpi=300, bbox_inches=Bbox(bb.get_points()))
        plt.close(fig)
m = pd.DataFrame(rows); m.to_csv(OUT / f'metrics_seed{SEED}.tsv', sep='\t', index=False)
pd.set_option('display.width', 200); print(m.drop(columns='title').round(3).to_string(index=False))
print('\nPanel titles:'); [print(f'  {r.section:28s} {r.panel:14s} {r.title}') for r in m.itertuples()]
print('\nPanels in', OUT)
