#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

PATHWAYS = [
    "CNA",
    "normal_enriched",
    "Invasion",
    "DNA_damage",
    "DNA_repair",
    "Cell_Cycle",
    "enabling_replicative_immortality",
    "resisting_cell_death",
    "evading_growth_supressors",
    "genome_instability_and_mutation",
]

QIAN_SAMPLES = ["42", "43", "47", "49", "51", "53", "54"]
GAO_SAMPLES = ["DCIS1", "TNBC1", "TNBC2", "TNBC3"]
MONCADA_SAMPLES = ["PDAC_A", "PDAC_B"]

def read_lines(path: Path) -> list[str]:
    with open(path) as f:
        return [x.strip() for x in f if x.strip()]

def must_exist(path: Path):
    if not path.exists():
        raise FileNotFoundError(str(path))
    return path

def load_json(path: Path):
    with open(path) as f:
        return json.load(f)

def add_row(rows, dataset_label, dataset_key, cancer_type, sample, pathway, js_path):
    d = load_json(js_path)
    rows.append({
        "dataset": dataset_label,
        "dataset_key": dataset_key,
        "cancer_type": cancer_type,
        "sample": sample,
        "pathway": pathway,
        "gene_count": d.get("gene_count"),
        "v_measure": d.get("v_measure"),
        "one_minus_v_measure": d.get("one_minus_v_measure"),
        "score": d.get("score"),
        "metric": d.get("metric", "1 - V-measure on final tumor/normal labels"),
        "is_cna": pathway == "CNA",
    })

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        default="/gpfs/research/fangroup/pb25e/malignant",
    )
    ap.add_argument(
        "--out_tsv",
        default="/gpfs/research/fangroup/pb25e/malignant/results/pathway_perturbation/pathway_scores_final_binary_vmeasure.tsv",
    )
    args = ap.parse_args()

    root = Path(args.root)
    rows = []

    # Gao
    for sid in GAO_SAMPLES:
        sample = f"sample_{sid}"
        add_row(
            rows, "Gao et al.", "gao2021", "breast", sample, "CNA",
            must_exist(root / f"results/pathway_perturbation/gao2021/{sample}/CNA/score_vmeasure_final_binary.json")
        )
        for p in PATHWAYS[1:]:
            add_row(
                rows, "Gao et al.", "gao2021", "breast", sample, p,
                must_exist(root / f"results/pathway_perturbation/gao2021/{sample}/{p}/score_vmeasure_final_binary.json")
            )

    # Qian
    for sid in QIAN_SAMPLES:
        sample = f"sample_{sid}"
        add_row(
            rows, "Qian et al.", "qian2020", "breast", sample, "CNA",
            must_exist(root / f"results/pathway_perturbation/qian2020/{sample}/CNA/score_vmeasure_final_binary.json")
        )
        for p in PATHWAYS[1:]:
            add_row(
                rows, "Qian et al.", "qian2020", "breast", sample, p,
                must_exist(root / f"results/pathway_perturbation/qian2020/{sample}/{p}/score_vmeasure_final_binary.json")
            )

    # Lee
    for sid in read_lines(root / "datasets/lee_et_al_2020/splits_lee2020/logs/samples.txt"):
        sample = f"sample_{sid}"
        add_row(
            rows, "Lee et al.", "lee2020", "colorectal", sample, "CNA",
            must_exist(root / f"results/pathway_perturbation/lee2020/{sample}/CNA/score_vmeasure_final_binary.json")
        )
        for p in PATHWAYS[1:]:
            add_row(
                rows, "Lee et al.", "lee2020", "colorectal", sample, p,
                must_exist(root / f"results/pathway_perturbation/lee2020/{sample}/{p}/score_vmeasure_final_binary.json")
            )

    # Olalekan
    for sid in read_lines(root / "datasets/olalekan_2021/splits_olalekan2021/logs/samples.txt"):
        sample = f"sample_{sid}"
        add_row(
            rows, "Olalekan et al.", "olalekan2021", "ovarian", sample, "CNA",
            must_exist(root / f"results/pathway_perturbation/olalekan2021/{sample}/CNA/score_vmeasure_final_binary.json")
        )
        for p in PATHWAYS[1:]:
            add_row(
                rows, "Olalekan et al.", "olalekan2021", "ovarian", sample, p,
                must_exist(root / f"results/pathway_perturbation/olalekan2021/{sample}/{p}/score_vmeasure_final_binary.json")
            )

    # Moncada
    for sid in MONCADA_SAMPLES:
        sample = sid
        add_row(
            rows, "Moncada et al.", "moncada2020", "pancreas", sample, "CNA",
            must_exist(root / f"results/pathway_perturbation/moncada2020/{sid}/CNA/score_vmeasure_final_binary.json")
        )
        for p in PATHWAYS[1:]:
            add_row(
                rows, "Moncada et al.", "moncada2020", "pancreas", sample, p,
                must_exist(root / f"results/pathway_perturbation/moncada2020/{sid}/{p}/score_vmeasure_final_binary.json")
            )

    df = pd.DataFrame(rows)
    df["pathway"] = pd.Categorical(df["pathway"], categories=PATHWAYS, ordered=True)
    df = df.sort_values(["dataset_key", "sample", "pathway"]).reset_index(drop=True)

    out = Path(args.out_tsv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep="\t", index=False)

    print(f"[OK] wrote {out}")
    print(df.head(30).to_string(index=False))

if __name__ == "__main__":
    main()