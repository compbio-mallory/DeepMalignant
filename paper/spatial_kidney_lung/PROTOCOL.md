# Kidney/lung Visium panel — analysis protocol (fixed before any sample is run)

Data: Zenodo 14620362 (TLS_VISIUM_USZ): FFPE Visium (Human Probe Set v1), 3 kidney (KC1-3) and
5 lung (LC1-5) cancer sections with expert spot annotations (h5ad column 'ground_truth').

Labels (tls_panel_labels.py): TUM -> Tumor; NOR, TLS, INFL, LN -> Normal; UNASSIGNED -> Excluded.
Secondary label set: TUM vs NOR only. Spot universe = Space Ranger filtered barcodes.
Eligible = >= 50 Tumor and >= 50 Normal spots (panel_eligibility.tsv).

Pipeline: identical to the CRC panel (scripts/visium_r3q6/crc_panel, including Amendment 2);
the copies in scripts/visium_r3q6/tls_panel differ only in data paths, the sample-name check,
the Space Ranger v2 spatial file name, and the secondary label rule (tls_vs_crc_panel.diff).
CopyKAT input, default parameters, same comparators, same evaluation and metrics
(precision, recall, F1 on each method's own labelled spots; all-tumor baseline).

Reporting: every eligible sample is reported.
