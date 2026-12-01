#!/usr/bin/env python3
"""Aggregate the CRC Visium panel (PROTOCOL.md + Amendment 1). Read-only on all section outputs.

Writes to results/visium_r3q6/crc_panel/aggregate/:
  panel_long.tsv          every section x method x label set x scope
  panel_summary.tsv       one row per section: prediction, DeepMalignant, best comparator, baseline
  patient_summary.tsv     per-patient medians
  method_overview.tsv     per-method medians across prospective sections + DeepMalignant win counts
No success threshold was pre-registered, so prediction-vs-outcome is reported as a continuous
association (Spearman) rather than a pass/fail table.
"""
import gzip
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr

ROOT = Path(os.environ.get('DM_ROOT', '/gpfs/research/fangroup/pb25e/malignant'))
ST = ROOT / 'gr_revision1/results/visium_r3q6'
P = ST / 'crc_panel'
OUT = P / 'aggregate'
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {'deepmalignant': 'DeepMalignant', 'constant': 'Constant-edge', 'copykat': 'CopyKAT',
         'scmf': 'scMalignantFinder', 'cancerfinder': 'Cancer-Finder', 'precancell': 'PreCanCell'}
COMPARATORS = ['scMalignantFinder', 'Cancer-Finder', 'PreCanCell', 'CopyKAT', 'Constant-edge']


def metrics(y, p):
    y, p = np.asarray(y, int), np.asarray(p, int)
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    ba = (rec + spec) / 2 if tp + fn and tn + fp else np.nan
    return dict(n=len(y), TP=tp, FP=fp, FN=fn, TN=tn, precision=prec, recall=rec,
                specificity=spec, F1=f1, balanced_accuracy=ba)


def label_free_check(base):
    """Same computation as panel_applicability.py (used only for the retrospective Rep2 row)."""
    pc = pd.read_csv(base / 'deepmalignant/run_public_gmm.per_cell.tsv', sep='\t')
    cells = pd.read_csv(base / 'graph_inputs/Cells.csv')['cell_name'].astype(str).tolist()
    genes = (base / 'graph_inputs/Genes.txt').read_text().splitlines()
    with gzip.open(base / 'graph_inputs/GeneExpression.mtx.gz', 'rb') as f:
        m = mmread(f).tocsc()
    umi = np.asarray(m.sum(axis=0 if m.shape == (len(genes), len(cells)) else 1)).ravel()
    umi = pd.Series(umi, index=cells)
    rho = pd.Series(pc.cna_burden.values).rank().corr(
        pd.Series(np.log10(umi.loc[pc.cell_name.astype(str)].values + 1)).rank())
    cl = pc.groupby('cluster').cna_burden.median()
    spread = (cl.max() - cl.min()) / cl.median()
    return dict(spearman_burden_logUMI=round(float(rho), 4), cluster_burden_spread=round(float(spread), 4),
                pass_depth=abs(rho) < 0.5, pass_spread=spread >= 0.15,
                predicted_applicable=bool(abs(rho) < 0.5 and spread >= 0.15))


elig = pd.read_csv(P / 'panel_eligibility.tsv', sep='\t')
elig = elig[elig.eligible].set_index('results_dir')
pred = pd.read_csv(P / 'predictions_before_evaluation.tsv', sep='\t').drop_duplicates('sample', keep='first')
pred = pred.set_index('sample')
reruns = pd.read_csv(P / 'resubmitted_jobs.tsv', sep='\t') if (P / 'resubmitted_jobs.tsv').is_file() else pd.DataFrame(columns=['sample'])

long_rows, missing = [], []
for slug, e in elig.iterrows():
    retro = bool(e.already_run)
    ev = (ST / 'crc_sn84_rep2' if retro else ST / slug) / 'evaluation'
    if not (ev / 'all_predictions_with_pathology.tsv').is_file():
        missing.append(slug)
        continue
    t = pd.read_csv(ev / 'all_predictions_with_pathology.tsv', sep='\t', index_col=0)
    t.index = t.index.astype(str)
    labels = pd.read_csv(ST / slug / 'pathologist_annotations.tsv', sep='\t').set_index('Barcode')
    labels.index = labels.index.astype(str)
    raw = labels['Pathologist Annotation'].astype(str).str.strip()
    truth = {'primary': labels.evaluation_label.map({'Tumor': 1, 'Normal': 0}),
             'secondary': pd.Series(np.where(raw.eq('tumor'), 1.0,
                                             np.where(raw.str.startswith('stroma_fibroblastic'), 0.0, np.nan)),
                                    index=labels.index)}
    for ls, y_all in truth.items():
        y_all = y_all.reindex(t.index)
        ok = y_all.notna()
        long_rows.append(dict(sample=slug, label_set=ls, scope='all_labelled', method='all_tumor_baseline',
                              **metrics(y_all[ok], np.ones(ok.sum()))))
        avail = {k: t[k].notna() for k in NAMES if k in t}
        common = ok.copy()
        for k in NAMES:
            if k in t and k != 'copykat':
                common &= avail[k]
        for k, name in NAMES.items():
            if k not in t:
                continue
            for scope, use in [('method_available', ok & avail[k]), ('common_five', common)]:
                if scope == 'common_five' and k == 'copykat':
                    continue
                if use.sum() == 0 or y_all[use].nunique() < 2:
                    long_rows.append(dict(sample=slug, label_set=ls, scope=scope, method=name, n=int(use.sum())))
                    continue
                long_rows.append(dict(sample=slug, label_set=ls, scope=scope, method=name,
                                      **metrics(y_all[use], t.loc[use, k])))

lng = pd.DataFrame(long_rows)
lng.to_csv(OUT / 'panel_long.tsv', sep='\t', index=False)

rows = []
for slug, e in elig.iterrows():
    if slug in missing:
        continue
    retro = bool(e.already_run)
    if retro:
        chk = label_free_check(ST / 'crc_sn84_rep2')
    elif slug in pred.index:
        chk = pred.loc[slug, ['spearman_burden_logUMI', 'cluster_burden_spread', 'pass_depth',
                              'pass_spread', 'predicted_applicable']].to_dict()
    else:
        chk = {}
    s = lng[(lng['sample'] == slug) & (lng.label_set == 'primary')]
    dm = s[(s.method == 'DeepMalignant') & (s.scope == 'method_available')].iloc[0]
    cmn = s[s.scope == 'common_five'].dropna(subset=['F1'])
    comp = cmn[cmn.method.isin(COMPARATORS)]
    best = comp.sort_values('F1', ascending=False).iloc[0] if len(comp) else None
    dm_c = cmn[cmn.method == 'DeepMalignant']
    rank_f1 = int((cmn.F1 > dm_c.F1.iloc[0]).sum() + 1) if len(dm_c) else np.nan
    rank_ba = int((cmn.balanced_accuracy > dm_c.balanced_accuracy.iloc[0]).sum() + 1) if len(dm_c) else np.nan
    base = s[s.method == 'all_tumor_baseline'].iloc[0]
    sec = lng[(lng['sample'] == slug) & (lng.label_set == 'secondary') & (lng.method == 'DeepMalignant')
              & (lng.scope == 'method_available')]
    rows.append(dict(
        section=e.section, sample=slug, patient=e.patient, role='retrospective' if retro else 'prospective',
        n_tumor=int(e.n_Tumor), n_normal=int(e.n_Normal), tumor_fraction=e.tumor_fraction_of_evaluable,
        **{k: chk.get(k) for k in ['spearman_burden_logUMI', 'cluster_burden_spread', 'predicted_applicable']},
        DM_F1=dm.F1, DM_precision=dm.precision, DM_recall=dm.recall, DM_specificity=dm.specificity,
        DM_balanced_accuracy=dm.balanced_accuracy, DM_rank_F1_of_5=rank_f1, DM_rank_BA_of_5=rank_ba,
        best_comparator=None if best is None else best.method,
        best_comparator_F1=np.nan if best is None else best.F1,
        best_comparator_BA=np.nan if best is None else best.balanced_accuracy,
        all_tumor_F1=base.F1,
        DM_F1_secondary=sec.F1.iloc[0] if len(sec) else np.nan,
        DM_BA_secondary=sec.balanced_accuracy.iloc[0] if len(sec) else np.nan,
        n_reruns=int((reruns['sample'] == slug).sum()) if len(reruns) else 0))
summ = pd.DataFrame(rows)
summ.to_csv(OUT / 'panel_summary.tsv', sep='\t', index=False)

pro = summ[summ.role == 'prospective']
pat = pro.groupby('patient').agg(sections=('sample', 'size'), DM_F1=('DM_F1', 'median'),
                                 DM_BA=('DM_balanced_accuracy', 'median'),
                                 best_comparator_F1=('best_comparator_F1', 'median'),
                                 all_tumor_F1=('all_tumor_F1', 'median'),
                                 depth_rho=('spearman_burden_logUMI', 'median'))
pat.to_csv(OUT / 'patient_summary.tsv', sep='\t')

cm = lng[(lng.label_set == 'primary') & (lng.scope == 'common_five') & lng['sample'].isin(pro['sample'])]
wide_f1 = cm.pivot(index='sample', columns='method', values='F1')
wide_ba = cm.pivot(index='sample', columns='method', values='balanced_accuracy')
ov = []
for mth in wide_f1.columns:
    r = dict(method=mth, sections=int(wide_f1[mth].notna().sum()),
             median_F1=wide_f1[mth].median(), median_BA=wide_ba[mth].median())
    if mth != 'DeepMalignant':
        both = wide_f1[['DeepMalignant', mth]].dropna()
        r['DM_wins_F1'] = int((both.DeepMalignant > both[mth]).sum())
        both = wide_ba[['DeepMalignant', mth]].dropna()
        r['DM_wins_BA'] = int((both.DeepMalignant > both[mth]).sum())
    ov.append(r)
ov = pd.DataFrame(ov).sort_values('median_F1', ascending=False)
ov.to_csv(OUT / 'method_overview.tsv', sep='\t', index=False)

pd.set_option('display.width', 250)
show = ['section', 'role', 'tumor_fraction', 'spearman_burden_logUMI', 'cluster_burden_spread',
        'predicted_applicable', 'DM_F1', 'DM_balanced_accuracy', 'DM_precision', 'DM_recall',
        'DM_rank_F1_of_5', 'DM_rank_BA_of_5', 'best_comparator', 'best_comparator_F1', 'all_tumor_F1',
        'DM_F1_secondary', 'n_reruns']
print('=== Per section (primary labels; DM on available spots; ranks among 5 methods on common spots, CopyKAT excluded as in the original evaluation) ===')
print(summ[show].round(3).to_string(index=False))
print('\n=== Per method, prospective sections, common spots ===')
print(ov.round(3).to_string(index=False))
print('\n=== Per patient (prospective) ===')
print(pat.round(3).to_string())
if len(pro) >= 4:
    for col in ['DM_balanced_accuracy', 'DM_F1']:
        r, pv = spearmanr(pro.spearman_burden_logUMI.abs(), pro[col])
        print(f'\nSpearman(|depth coupling|, {col}) across {len(pro)} prospective sections: rho={r:.3f}, p={pv:.3f}')
if missing:
    print('\nMISSING evaluation for:', ', '.join(missing))
print('\nWritten to', OUT)
