#!/usr/bin/env python3
from pathlib import Path

ROOT = Path("/gpfs/research/fangroup/pb25e/malignant")

PATHWAYS = [
    ("normal_enriched", 15),
    ("Invasion", 97),
    ("DNA_damage", 110),
    ("DNA_repair", 119),
    ("Cell_Cycle", 137),
    ("enabling_replicative_immortality", 275),
    ("resisting_cell_death", 436),
    ("evading_growth_supressors", 926),
    ("genome_instability_and_mutation", 1105),
]

rows = []

def add_row(sample_tag, pathway, gene_count, baseline, observed, null_glob_root, out_root):
    rows.append([
        sample_tag, pathway, str(gene_count),
        str(baseline), str(observed), str(null_glob_root), str(out_root)
    ])

# PDAC_A
baseline = ROOT / "results/autocall2_locked_v1/moncada2020/per_sample/PDAC_A/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"
for p, gc in PATHWAYS:
    observed = ROOT / f"results/pathway_perturbation/moncada2020/PDAC_A/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
    null_root = ROOT / f"results/pathway_null_pdacA/{p}"
    out_root = ROOT / f"results/pathway_null_pdacA_vmeasure/{p}"
    add_row("PDAC_A", p, gc, baseline, observed, null_root, out_root)

# PDAC_B
baseline = ROOT / "results/autocall2_locked_v1/moncada2020/per_sample/PDAC_B/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"
for p, gc in PATHWAYS:
    observed = ROOT / f"results/pathway_perturbation/moncada2020/PDAC_B/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
    null_root = ROOT / f"results/pathway_null_final2/moncada2020/PDAC_B/{p}"
    out_root = ROOT / f"results/pathway_null_final2_summary_vmeasure/moncada2020/PDAC_B/{p}"
    add_row("PDAC_B", p, gc, baseline, observed, null_root, out_root)

# DCIS1
baseline = ROOT / "results/autocall2_locked_v1/gao2021/per_sample/sample_DCIS1/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"
for p, gc in PATHWAYS:
    observed = ROOT / f"results/pathway_perturbation/gao2021/sample_DCIS1/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
    null_root = ROOT / f"results/pathway_null_final2/gao2021/sample_DCIS1/{p}"
    out_root = ROOT / f"results/pathway_null_final2_summary_vmeasure/gao2021/sample_DCIS1/{p}"
    add_row("DCIS1", p, gc, baseline, observed, null_root, out_root)

# SMC01
baseline = ROOT / "results/autocall2_locked_v1/lee2020/per_sample/SMC01/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"
for p, gc in PATHWAYS:
    observed = ROOT / f"results/pathway_perturbation/lee2020/sample_SMC01/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
    null_root = ROOT / f"results/pathway_null_final2/lee2020/sample_SMC01/{p}"
    out_root = ROOT / f"results/pathway_null_final2_summary_vmeasure/lee2020/sample_SMC01/{p}"
    add_row("SMC01", p, gc, baseline, observed, null_root, out_root)

out = ROOT / "slurm" / "vmeasure_null_manifest.tsv"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    f.write("sample_tag\tpathway\tgene_count\tbaseline_per_cell\tobserved_per_cell\tnull_root\tout_root\n")
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")

print(f"[OK] wrote {out}")
print(f"[INFO] n_jobs={len(rows)}")