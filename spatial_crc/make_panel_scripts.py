#!/usr/bin/env python3
"""Create the CRC-panel copies of the SN84 Rep2 pipeline scripts.

Each copy is the ORIGINAL file with a small list of exact text replacements that only
(a) turn the hard-coded sample into a command-line/environment parameter, and
(b) make prepare_inputs read the frozen pre-registered labels instead of re-deriving them.
Every replacement must match the expected number of times, otherwise nothing is written.
A unified diff of every copy against its original is saved for the record.
"""
import difflib
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('DM_ROOT', '/gpfs/research/fangroup/pb25e/malignant'))
REV = ROOT / 'gr_revision1'
SRC = REV / 'scripts/visium_r3q6/crc_annotated'
SH = REV / 'scripts/visium_r3q6'
SL = REV / 'slurm/visium_r3q6/crc_annotated'
DST = REV / 'scripts/visium_r3q6/crc_panel'
DSL = REV / 'slurm/visium_r3q6/crc_panel'

OLD_LABEL_BLOCK_START = 'ann_path = (\n'
OLD_LABEL_BLOCK_END = 'ann.to_csv(\n    BASE / "pathologist_annotations.tsv",\n    sep="\\t", index=False\n)\n'
NEW_LABEL_BLOCK = (
    '# Frozen pre-registered labels written by crc_panel_labels.py; read only here.\n'
    'ann = pd.read_csv(BASE / "pathologist_annotations.tsv", sep="\\t")\n'
    '\n'
    'assert len(ann) == len(barcodes)\n'
    'assert set(ann["Barcode"]) == set(barcodes)\n'
)

SPECS = [
    (SRC / 'prepare_inputs.py', DST / 'panel_prepare_inputs.py', [
        ('SAMPLE = "crc_sn84_rep2"\n',
         'import sys\nSAMPLE = sys.argv[1]\nSECTION = sys.argv[2]\n', 1),
        ('    / "SN84_A120838_Rep2"\n', '    / SECTION\n', 1),
        ('LABEL_BLOCK', None, 1),
    ]),
    (SRC / 'align_rna.py', DST / 'panel_align_rna.py', [
        ('from pathlib import Path\n', 'import sys\nfrom pathlib import Path\n', 1),
        ('for sample in ("crc_sn84_rep2",):', 'for sample in (sys.argv[1],):', 1),
    ]),
    (SRC / 'prepare_cna.R', DST / 'panel_prepare_cna.R', [
        ('for (sample in c("crc_sn84_rep2")) {', 'for (sample in commandArgs(trailingOnly=TRUE)[1]) {', 1),
    ]),
    (SRC / 'prepare_graph_files.py', DST / 'panel_prepare_graph_files.py', [
        ('assert sample in ("crc_sn84_rep2",)', 'assert sample.startswith("crc_sn"), sample', 1),
    ]),
    (SRC / 'export_cna.R', DST / 'panel_export_cna.R', [
        ('stopifnot(sample %in% c("crc_sn84_rep2"))', 'stopifnot(startsWith(sample, "crc_sn"))', 1),
    ]),
    (SRC / 'evaluate_and_plot.py', DST / 'panel_evaluate_and_plot.py', [
        ('SAMPLE = "crc_sn84_rep2"\n',
         'import sys\nSAMPLE = sys.argv[1]\nSECTION = sys.argv[2]\nEXPECTED_CLEAR = int(sys.argv[3])\n', 1),
        ('    / "extracted/sample/SN84_A120838_Rep2/spatial"\n',
         '    / "extracted/sample" / SECTION / "spatial"\n', 1),
        ('if table["truth"].notna().sum() != 640:', 'if table["truth"].notna().sum() != EXPECTED_CLEAR:', 1),
        ('raise ValueError("Expected 640 clear pathology labels")',
         'raise ValueError(f"Expected {EXPECTED_CLEAR} clear pathology labels")', 1),
    ]),
    (SH / 'run_precancell.R', DST / 'panel_run_precancell.R', [
        ('stopifnot(sample %in% c("gbm", "ovarian", "crc_sn84_rep2"))',
         'stopifnot(startsWith(sample, "crc_sn"))', 1),
    ]),
    (SL / 'copykat.sbatch', DSL / 'copykat.sbatch', [
        ('SAMPLE=crc_sn84_rep2\n', 'SAMPLE="${SAMPLE:?set SAMPLE}"\n', 1),
    ]),
    (SL / 'prepare_graphs.sbatch', DSL / 'prepare_graphs.sbatch', [
        ('SAMPLE=crc_sn84_rep2\n', 'SAMPLE="${SAMPLE:?set SAMPLE}"\n', 1),
        ('SRC="$REV/scripts/visium_r3q6/crc_annotated"', 'SRC="$REV/scripts/visium_r3q6/crc_panel"', 1),
        ('"$SRC/prepare_cna.R"', '"$SRC/panel_prepare_cna.R" "$SAMPLE"', 1),
        ('"$SRC/align_rna.py"', '"$SRC/panel_align_rna.py" "$SAMPLE"', 1),
        ('"$SRC/prepare_graph_files.py"', '"$SRC/panel_prepare_graph_files.py"', 1),
        ('"$SRC/export_cna.R"', '"$SRC/panel_export_cna.R"', 1),
    ]),
    (SL / 'train_models.sbatch', DSL / 'train_models.sbatch', [
        ('SAMPLE=crc_sn84_rep2\n', 'SAMPLE="${SAMPLE:?set SAMPLE}"\n', 1),
    ]),
    (SL / 'rna_benchmarks.sbatch', DSL / 'rna_benchmarks.sbatch', [
        ('SAMPLE=crc_sn84_rep2\n', 'SAMPLE="${SAMPLE:?set SAMPLE}"\n', 1),
        ('"$REV/scripts/visium_r3q6/run_precancell.R"',
         '"$REV/scripts/visium_r3q6/crc_panel/panel_run_precancell.R"', 1),
    ]),
]


def apply(text, reps, name):
    for old, new, n in reps:
        if old == 'LABEL_BLOCK':
            a = text.find(OLD_LABEL_BLOCK_START)
            b = text.find(OLD_LABEL_BLOCK_END)
            if a < 0 or b < 0 or b < a or text.count(OLD_LABEL_BLOCK_START) != 1:
                raise SystemExit(f'{name}: label block not found exactly once')
            text = text[:a] + NEW_LABEL_BLOCK + text[b + len(OLD_LABEL_BLOCK_END):]
            continue
        c = text.count(old)
        if c != n:
            raise SystemExit(f'{name}: expected {n} match(es) of {old!r}, found {c}')
        text = text.replace(old, new)
    return text


outputs, diffs = [], []
for src, dst, reps in SPECS:
    original = src.read_text()
    new = apply(original, reps, src.name)
    if 'crc_sn84_rep2' in new or 'SN84_A120838_Rep2' in new:
        raise SystemExit(f'{dst.name}: hard-coded SN84 Rep2 reference remains')
    outputs.append((dst, new))
    diffs.append(''.join(difflib.unified_diff(
        original.splitlines(True), new.splitlines(True), fromfile=str(src), tofile=str(dst))))

DST.mkdir(parents=True, exist_ok=True)
DSL.mkdir(parents=True, exist_ok=True)
for dst, new in outputs:
    dst.write_text(new)
    print('wrote', dst)
(DST / 'panel_vs_original.diff').write_text('\n'.join(diffs))
print('diff saved:', DST / 'panel_vs_original.diff')
