#!/usr/bin/env python3
"""combined_perturbation_plot_v2.py -> combined_perturbation_plot_final.py
   (Prof. Mallory's edits): no legend title, no 'Median | Observed' legend entry,
   larger panel titles and y-axis label, legend in 2 rows of 5."""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
reps = [
    ('ax.set_title(title, fontsize=14, pad=15)', 'ax.set_title(title, fontsize=21, pad=15)', 3),
    ('"Perturbation score",\n        fontsize=16,', '"Perturbation score",\n        fontsize=24,', 1),
    ('        title="Pathways / CNA",\n        title_fontsize=18,\n', '', 1),
    ('        ncol=6,\n', '        ncol=5,\n', 1),
    ('    legend_handles.append(\n        Line2D(\n            [0],\n            [0],\n            color="black",\n'
     '            lw=2,\n            label="Median (A-D) | Observed score (E-H)"\n        )\n    )\n', '', 1),
]
for old, new, n in reps:
    c = s.count(old)
    if c != n:
        sys.exit(f"[FATAL] expected {n} match(es), found {c}: {old[:50]!r}")
    s = s.replace(old, new)
open(dst, "w").write(s)
print(f"[OK] wrote {dst}")
