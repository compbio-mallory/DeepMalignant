#!/usr/bin/env python3
"""plot_dna_benchmark_v2.py -> plot_dna_benchmark.py: adds infercna (findMalignant) as a seventh method."""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
reps = [
    ('df = pd.read_csv(INPUT, sep="\\t")\n',
     'df = pd.read_csv(INPUT, sep="\\t")\n'
     'df = pd.concat([df, pd.read_csv(INPUT.parent / "GSE185269_infercna_findMalignant_metrics.tsv", sep="\\t")],\n'
     '               ignore_index=True)\n', 1),
    ('    "CopyKAT",\n    "CancerFinder",\n]', '    "CopyKAT",\n    "infercna",\n    "CancerFinder",\n]', 1),
    ('    "CopyKAT": "#56B4E9",\n', '    "CopyKAT": "#56B4E9",\n    "infercna": "#0072B2",\n', 1),
    ('    "CopyKAT": "CopyKAT",\n', '    "CopyKAT": "CopyKAT",\n    "infercna": "infercna",\n', 1),
    ('offsets = np.linspace(-0.52, 0.52, len(METHOD_ORDER))', 'offsets = np.linspace(-0.66, 0.66, len(METHOD_ORDER))', 1),
    ('bar_width = 0.20', 'bar_width = 0.19', 1),
    ('ax.set_xlim(base[0] - 0.85, base[-1] + 0.85)', 'ax.set_xlim(base[0] - 0.95, base[-1] + 0.95)', 1),
    ('            fontsize=8.5,\n', '            fontsize=8,\n', 1),
    ('stem = OUT / "GSE185269_orthogonal_DNA_benchmark_six_methods_v2"',
     'stem = OUT / "GSE185269_orthogonal_DNA_benchmark_seven_methods_v2"', 1),
]
for old, new, n in reps:
    c = s.count(old)
    if c != n:
        sys.exit(f"[FATAL] expected {n}, found {c}: {old[:60]!r}")
    s = s.replace(old, new)
open(dst, "w").write(s); print("[OK] wrote", dst)
