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

def read_lines(path):
    with open(path) as f:
        return [x.strip() for x in f if x.strip()]

def add_row(rows, kind, dataset, sample, pathway, gene_count, baseline, perturbed, out_json):
    rows.append([
        kind, dataset, sample, pathway, str(gene_count),
        str(baseline), str(perturbed), str(out_json)
    ])

rows = []

# ---------------- Gao ----------------
for sid in ["DCIS1", "TNBC1", "TNBC2", "TNBC3"]:
    sample = f"sample_{sid}"
    baseline = ROOT / f"results/autocall2_locked_v1/gao2021/per_sample/{sample}/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"

    cna_pert = ROOT / f"results/const_edge_weight/gao2021/per_sample/{sample}/run.autocall2_centerNone_const1_v1.unsup_cluster_tumor_eval.per_cell.tsv"
    cna_out = ROOT / f"results/pathway_perturbation/gao2021/{sample}/CNA/score_vmeasure_final_binary.json"
    add_row(rows, "cna", "gao2021", sample, "CNA", "NA", baseline, cna_pert, cna_out)

    for p, gc in PATHWAYS:
        pert = ROOT / f"results/pathway_perturbation/gao2021/{sample}/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
        out = ROOT / f"results/pathway_perturbation/gao2021/{sample}/{p}/score_vmeasure_final_binary.json"
        add_row(rows, "pathway", "gao2021", sample, p, gc, baseline, pert, out)

# ---------------- Qian ----------------
for sid in ["42", "43", "47", "49", "51", "53", "54"]:
    sample = f"sample_{sid}"
    run_dir = ROOT / f"results/autocall2_locked_v1/qian2020/runs/qian2020_RNAfeat_CNAedge_leiden_autocall2_locked_v1_sample_{sid}"
    baseline = run_dir / f"qian2020_RNAfeat_CNAedge_leiden_autocall2_locked_v1_sample_{sid}.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"

    cna_pert = ROOT / f"results/const_edge_weight/qian2020/per_sample/{sample}/run.const1_leiden_k30_res2.unsup_cluster_tumor_eval.per_cell.tsv"
    cna_out = ROOT / f"results/pathway_perturbation/qian2020/{sample}/CNA/score_vmeasure_final_binary.json"
    add_row(rows, "cna", "qian2020", sample, "CNA", "NA", baseline, cna_pert, cna_out)

    for p, gc in PATHWAYS:
        pert = ROOT / f"results/pathway_perturbation/qian2020/{sample}/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
        out = ROOT / f"results/pathway_perturbation/qian2020/{sample}/{p}/score_vmeasure_final_binary.json"
        add_row(rows, "pathway", "qian2020", sample, p, gc, baseline, pert, out)

# ---------------- Lee ----------------
for sid in read_lines(ROOT / "datasets/lee_et_al_2020/splits_lee2020/logs/samples.txt"):
    sample = f"sample_{sid}"
    baseline = ROOT / f"results/autocall2_locked_v1/lee2020/per_sample/{sid}/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"

    cna_pert = ROOT / f"results/const_edge_weight/lee2020/per_sample/{sample}/run.const1_leiden_k30_res2.unsup_cluster_tumor_eval.per_cell.tsv"
    cna_out = ROOT / f"results/pathway_perturbation/lee2020/{sample}/CNA/score_vmeasure_final_binary.json"
    add_row(rows, "cna", "lee2020", sample, "CNA", "NA", baseline, cna_pert, cna_out)

    for p, gc in PATHWAYS:
        pert = ROOT / f"results/pathway_perturbation/lee2020/{sample}/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
        out = ROOT / f"results/pathway_perturbation/lee2020/{sample}/{p}/score_vmeasure_final_binary.json"
        add_row(rows, "pathway", "lee2020", sample, p, gc, baseline, pert, out)

# ---------------- Olalekan ----------------
for sid in read_lines(ROOT / "datasets/olalekan_2021/splits_olalekan2021/logs/samples.txt"):
    sample = f"sample_{sid}"
    baseline = ROOT / f"results/autocall2_locked_v1/olalekan2021/per_sample/{sid}/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"

    cna_pert = ROOT / f"results/const_edge_weight/olalekan2021/per_sample/{sample}/run.const1_leiden_k30_res2.unsup_cluster_tumor_eval.per_cell.tsv"
    cna_out = ROOT / f"results/pathway_perturbation/olalekan2021/{sample}/CNA/score_vmeasure_final_binary.json"
    add_row(rows, "cna", "olalekan2021", sample, "CNA", "NA", baseline, cna_pert, cna_out)

    for p, gc in PATHWAYS:
        pert = ROOT / f"results/pathway_perturbation/olalekan2021/{sample}/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
        out = ROOT / f"results/pathway_perturbation/olalekan2021/{sample}/{p}/score_vmeasure_final_binary.json"
        add_row(rows, "pathway", "olalekan2021", sample, p, gc, baseline, pert, out)

# ---------------- Moncada ----------------
for sid in ["PDAC_A", "PDAC_B"]:
    sample = sid
    baseline = ROOT / f"results/autocall2_locked_v1/moncada2020/per_sample/{sid}/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"

    cna_pert = ROOT / f"results/const_edge_weight/moncada2020/per_sample/sample_{sid}/run.const1_leiden_k30_res2.unsup_cluster_tumor_eval.per_cell.tsv"
    cna_out = ROOT / f"results/pathway_perturbation/moncada2020/{sid}/CNA/score_vmeasure_final_binary.json"
    add_row(rows, "cna", "moncada2020", sample, "CNA", "NA", baseline, cna_pert, cna_out)

    for p, gc in PATHWAYS:
        pert = ROOT / f"results/pathway_perturbation/moncada2020/{sid}/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
        out = ROOT / f"results/pathway_perturbation/moncada2020/{sid}/{p}/score_vmeasure_final_binary.json"
        add_row(rows, "pathway", "moncada2020", sample, p, gc, baseline, pert, out)

out = ROOT / "slurm" / "vmeasure_observed_manifest.tsv"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    f.write("kind\tdataset\tsample\tpathway\tgene_count\tbaseline_per_cell\tperturbed_per_cell\tout_json\n")
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")

print(f"[OK] wrote {out}")
print(f"[INFO] n_jobs={len(rows)}")