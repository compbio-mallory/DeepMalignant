#!/usr/bin/env python3
"""Create the kidney/lung (TLS_VISIUM_USZ) panel copies of the frozen CRC-panel scripts.

Each copy is the committed crc_panel file with exact replacements that only change
(a) the dataset location and results/log folders, (b) the sample-name check,
(c) the Space Ranger v2 spatial file name, and (d) the secondary label rule
(TUM vs NOR only). Every replacement must match exactly once. A diff is saved.
"""
import difflib
import os
from pathlib import Path

ROOT = Path(os.environ.get('DM_ROOT', '/gpfs/research/fangroup/pb25e/malignant'))
REV = ROOT / 'gr_revision1'
SC, SLC = REV / 'scripts/visium_r3q6/crc_panel', REV / 'slurm/visium_r3q6/crc_panel'
ST, SLT = REV / 'scripts/visium_r3q6/tls_panel', REV / 'slurm/visium_r3q6/tls_panel'
TLS10X = 'datasets/visium_r3q6/tls_kidney_lung/extracted/TLS_VISIUM_USZ/10x_Visium'

SPECS = [
    ('s', 'panel_prepare_inputs.py', [
        ('    ROOT / "datasets/visium_r3q6/crc_annotated/extracted/sample"\n', f'    ROOT / "{TLS10X}"\n')]),
    ('s', 'panel_align_rna.py', []),
    ('s', 'panel_prepare_cna.R', []),
    ('s', 'panel_prepare_graph_files.py', [
        ('assert sample.startswith("crc_sn"), sample', 'assert sample.startswith("tls_"), sample')]),
    ('s', 'panel_export_cna.R', [
        ('stopifnot(startsWith(sample, "crc_sn"))', 'stopifnot(startsWith(sample, "tls_"))')]),
    ('s', 'panel_run_precancell.R', [
        ('stopifnot(startsWith(sample, "crc_sn"))', 'stopifnot(startsWith(sample, "tls_"))')]),
    ('s', 'panel_evaluate_and_plot.py', [
        ('    ROOT / "datasets/visium_r3q6/crc_annotated"\n    / "extracted/sample" / SECTION / "spatial"\n',
         f'    ROOT / "{TLS10X}" / SECTION / "spatial"\n'),
        ('    path = SOURCE / "tissue_positions_list.csv"\n    df = pd.read_csv(path, header=None)\n',
         '    path = SOURCE / "tissue_positions.csv"\n    df = pd.read_csv(path)\n')]),
    ('s', 'panel_applicability.py', [
        ("PRED = ST / 'crc_panel/predictions_before_evaluation.tsv'",
         "PRED = ST / 'tls_panel/predictions_before_evaluation.tsv'")]),
    ('s', 'panel_extra_metrics.py', [
        ("np.where(raw.eq('tumor'), 1.0,\n                                np.where(raw.str.startswith('stroma_fibroblastic'), 0.0, np.nan))",
         "np.where(raw.eq('TUM'), 1.0,\n                                np.where(raw.eq('NOR'), 0.0, np.nan))")]),
    ('s', 'submit_panel.sh', [
        ('P="$REV/results/visium_r3q6/crc_panel"', 'P="$REV/results/visium_r3q6/tls_panel"'),
        ('S="$REV/scripts/visium_r3q6/crc_panel"', 'S="$REV/scripts/visium_r3q6/tls_panel"'),
        ('SL="$REV/slurm/visium_r3q6/crc_panel"', 'SL="$REV/slurm/visium_r3q6/tls_panel"'),
        ('LOG="$REV/logs/visium_r3q6/crc_panel"', 'LOG="$REV/logs/visium_r3q6/tls_panel"'),
        ("st / 'crc_panel/panel_eligibility.tsv'", "st / 'tls_panel/panel_eligibility.tsv'"),
        ("root / 'datasets/visium_r3q6/crc_annotated/extracted/sample' / r.section", f"root / '{TLS10X}' / r.section"),
        ('-J "p2_$slug" --dependency', '-J "p2_$slug" --mem=80G --time=08:00:00 --dependency'),
        ('-J "p3_$slug" --dependency', '-J "p3_$slug" --mem=32G --time=03:00:00 --dependency'),
        ('-J "p4_$slug" --dependency', '-J "p4_$slug" --mem=32G --time=06:00:00 --dependency'),
        ('-J "p5_$slug" --dependency', '-J "p5_$slug" --mem=32G --time=04:00:00 --dependency')]),
    ('s', 'resume_panel.sh', [
        ('P="$REV/results/visium_r3q6/crc_panel"', 'P="$REV/results/visium_r3q6/tls_panel"'),
        ('SL="$REV/slurm/visium_r3q6/crc_panel"', 'SL="$REV/slurm/visium_r3q6/tls_panel"'),
        ('LOG="$REV/logs/visium_r3q6/crc_panel"', 'LOG="$REV/logs/visium_r3q6/tls_panel"'),
        ('--mem=48G --time=06:00:00', '--mem=80G --time=08:00:00')]),
    ('l', 'prepare_inputs.sbatch', [('crc_panel/panel_prepare_inputs.py', 'tls_panel/panel_prepare_inputs.py')]),
    ('l', 'copykat.sbatch', []),
    ('l', 'prepare_graphs.sbatch', [('SRC="$REV/scripts/visium_r3q6/crc_panel"', 'SRC="$REV/scripts/visium_r3q6/tls_panel"')]),
    ('l', 'train_models.sbatch', []),
    ('l', 'rna_benchmarks.sbatch', [('crc_panel/panel_run_precancell.R', 'tls_panel/panel_run_precancell.R')]),
    ('l', 'applicability.sbatch', [('crc_panel/panel_applicability.py', 'tls_panel/panel_applicability.py')]),
    ('l', 'evaluate.sbatch', [
        ('PRED="$REV/results/visium_r3q6/crc_panel/predictions_before_evaluation.tsv"',
         'PRED="$REV/results/visium_r3q6/tls_panel/predictions_before_evaluation.tsv"'),
        ('crc_panel/panel_evaluate_and_plot.py', 'tls_panel/panel_evaluate_and_plot.py'),
        ('crc_panel/panel_extra_metrics.py', 'tls_panel/panel_extra_metrics.py')]),
]

outs, diffs = [], []
for kind, name, reps in SPECS:
    src = (SC if kind == 's' else SLC) / name
    dst = (ST if kind == 's' else SLT) / name
    text = src.read_text()
    new = text
    for old, rep in reps:
        c = new.count(old)
        if c != 1:
            raise SystemExit(f'{name}: expected 1 match of {old!r}, found {c}')
        new = new.replace(old, rep)
    if kind == 'l' or name.endswith('.sh'):
        left = [l for l in new.splitlines() if 'crc_panel' in l]
        if left:
            raise SystemExit(f'{name}: crc_panel reference remains: {left}')
    outs.append((dst, new))
    diffs.append(''.join(difflib.unified_diff(text.splitlines(True), new.splitlines(True), str(src), str(dst))))

ST.mkdir(parents=True, exist_ok=True)
SLT.mkdir(parents=True, exist_ok=True)
for dst, new in outs:
    dst.write_text(new)
    if dst.suffix == '.sh':
        dst.chmod(0o755)
    print('wrote', dst)
(ST / 'tls_vs_crc_panel.diff').write_text('\n'.join(diffs))
print('diff saved:', ST / 'tls_vs_crc_panel.diff')
