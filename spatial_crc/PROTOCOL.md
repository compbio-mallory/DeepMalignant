# CRC Visium panel — analysis protocol (fixed before any panel section is run)

Purpose: test the unchanged DeepMalignant pipeline on additional pathologist-annotated
Visium sections (Valdeolivas et al., Zenodo 7739700) for reviewer R3 Q6.

## Sections
All 14 sections were screened with one label rule (scripts/visium_r3q6/crc_panel/crc_panel_labels.py):
- Tumor = annotation exactly "tumor"
- Excluded = tumor mixtures (any label starting "tumor&"/"tumor "), "exclude", missing
- Normal = every other (non-neoplastic) category
Eligible = >= 50 Tumor and >= 50 Normal spots. Result: panel_eligibility.tsv
(11 sections, 6 patients; SN84_A120838_Rep1 and both A798015 sections ineligible).

## Pipeline (no changes allowed after any panel evaluation is seen)
- Same preprocessing, CopyKAT input, graph construction, DeepMalignant training and
  GMM calling as in the manuscript, default parameters, same random seed.
- Same comparators as the existing Visium analyses (Cancer-Finder, scMalignantFinder,
  PreCanCell, CopyKAT, constant-edge DeepMalignant).

## Metrics (per section, then median per patient and overall)
F1, precision, recall, balanced accuracy on Tumor vs Normal spots; plus the F1 and
balanced accuracy of an "all spots tumor" baseline for each section.

## Label-free applicability check (computed before evaluation)
From the DeepMalignant outputs only (no labels):
1. Depth coupling: |Spearman(per-spot cna_burden, log10 UMI)|; pass if < 0.5
2. Burden spread: (max - min) / median of cluster-level burden; pass if >= 0.15
Predicted "applicable" = passes both. Thresholds were chosen from the four sections
analysed previously (CRC SN84 Rep2, prostate H2_1, ovarian, GBM), which is why the panel
is the test. Predictions are written to predictions_before_evaluation.tsv and frozen
before any evaluation is run.

## Reporting
Every eligible section is reported (main or supplement), with its prediction and outcome,
whether favourable or not. Any later addition (e.g., OSCC) is recorded below as a dated
amendment before it is run.

## Amendments
(none)

### Amendment 1 — 2026-11-19T15:55Z, before any panel section was run
1. Secondary label set added for consistency with the original SN84 Rep2 analysis:
   Tumor = "tumor"; Normal = labels starting "stroma_fibroblastic"; all else Excluded.
   The primary (frozen) label set remains the pre-specified endpoint; both are reported.
2. Clarification: cluster burden = median of per-spot cna_burden within each Leiden cluster
   (deepmalignant/run_public_gmm.per_cell.tsv); depth = total UMI from graph_inputs counts.
3. SN84_A120838_Rep2 informed the thresholds, so it is reported as retrospective, not as a
   prospective test.
4. Pipeline scripts were parameterized for multiple sections only (panel_vs_original.diff);
   no model, parameter or preprocessing changes. Evaluation is gated on a recorded prediction.

### Amendment 2 — 2026-11-19T18:52Z, technical, after 9 of 10 evaluations
panel_evaluate_and_plot.py could not read an empty run_public_gmm.tumor_clusters.txt (the GMM
selected no tumor cluster in SN123_A551763_Rep1). The reader now treats an empty file as "no
tumor clusters" (all spots predicted normal). Verified identical parsing for every non-empty file.
Other technical reruns (disk quota exceeded) are listed in resubmitted_jobs.tsv.
