#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import adjusted_rand_score


PATHWAYS = [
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


def read_sample_list(path: str) -> list[str]:
    with open(path) as f:
        return [x.strip() for x in f if x.strip()]


def load_binary_labels(per_cell_tsv: Path) -> pd.DataFrame:
    df = pd.read_csv(per_cell_tsv, sep="\t")
    if "cell_name" not in df.columns or "pred_is_tumor" not in df.columns:
        raise ValueError(f"{per_cell_tsv} must contain cell_name and pred_is_tumor")
    df = df[["cell_name", "pred_is_tumor"]].copy()
    df["cell_name"] = df["cell_name"].astype(str)
    df["pred_is_tumor"] = pd.to_numeric(df["pred_is_tumor"], errors="raise").astype(int)
    return df


def aligned_ari(path_a: Path, path_b: Path) -> float:
    a = load_binary_labels(path_a)
    b = load_binary_labels(path_b)
    merged = a.merge(b, on="cell_name", suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError(f"No overlapping cells between:\n{path_a}\nand\n{path_b}")
    return float(
        adjusted_rand_score(
            merged["pred_is_tumor_a"].to_numpy(),
            merged["pred_is_tumor_b"].to_numpy(),
        )
    )


def add_row(rows, dataset_label, dataset_key, cancer_type, sample, pathway, baseline, perturbed):
    ari = aligned_ari(baseline, perturbed)
    rows.append({
        "dataset": dataset_label,
        "dataset_key": dataset_key,
        "cancer_type": cancer_type,
        "sample": sample,
        "pathway": pathway,
        "ari": ari,
        "one_minus_ari": 1.0 - ari,
        "removed_gene_count": None,
        "score": 1.0 - ari,
        "is_cna": pathway == "CNA",
        "metric": "ARI on final tumor/normal labels",
    })


def must_exist(path: Path):
    if not path.exists():
        raise FileNotFoundError(str(path))
    return path


def find_existing(base_dir: Path, candidates: list[str]) -> Path:
    for name in candidates:
        p = base_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No candidate file found in {base_dir}\nTried:\n" + "\n".join(candidates)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        default="/gpfs/research/fangroup/pb25e/malignant",
        help="Project root",
    )
    ap.add_argument(
        "--out_tsv",
        default="/gpfs/research/fangroup/pb25e/malignant/results/pathway_perturbation/pathway_scores_final_binary.tsv",
        help="Output TSV for Fig 7/8",
    )
    args = ap.parse_args()

    root = Path(args.root)
    rows = []

    # ---------------- Gao ----------------
    for sid in GAO_SAMPLES:
        sample = f"sample_{sid}"
        baseline = must_exist(
            root / f"results/autocall2_locked_v1/gao2021/per_sample/{sample}/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"
        )

        cna = find_existing(
            root / f"results/const_edge_weight/gao2021/per_sample/{sample}",
            [
                "run.autocall2_centerNone_const1_v1.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv",
            ],
        )
        add_row(rows, "Gao et al.", "gao2021", "breast", sample, "CNA", baseline, cna)

        for p in PATHWAYS:
            pert = must_exist(
                root / f"results/pathway_perturbation/gao2021/{sample}/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
            )
            add_row(rows, "Gao et al.", "gao2021", "breast", sample, p, baseline, pert)

    # ---------------- Qian ----------------
    for sid in QIAN_SAMPLES:
        sample = f"sample_{sid}"
       
        baseline = find_existing(
            root / f"results/autocall2_locked_v1/qian2020/runs/qian2020_RNAfeat_CNAedge_leiden_autocall2_locked_v1_sample_{sid}",
            [
                f"qian2020_RNAfeat_CNAedge_leiden_autocall2_locked_v1_sample_{sid}.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv",
                f"qian2020_RNAfeat_CNAedge_leiden_autocall2_locked_v1_sample_{sid}.autocall2.unsup_cluster_tumor_eval.per_cell.tsv",
                f"qian2020_RNAfeat_CNAedge_leiden_autocall2_locked_v1_sample_{sid}.unsup_cluster_tumor_eval.per_cell.tsv",
            ],
        )

        cna = find_existing(
            root / f"results/const_edge_weight/qian2020/per_sample/{sample}",
            [
                "run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.autocall2_centerNone_const1_v1.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.const1_leiden_k30_res2.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv",
            ],
        )
        add_row(rows, "Qian et al.", "qian2020", "breast", sample, "CNA", baseline, cna)

        for p in PATHWAYS:
            pert = must_exist(
                root / f"results/pathway_perturbation/qian2020/{sample}/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
            )
            add_row(rows, "Qian et al.", "qian2020", "breast", sample, p, baseline, pert)

    # ---------------- Lee ----------------
    lee_samples = read_sample_list(str(root / "datasets/lee_et_al_2020/splits_lee2020/logs/samples.txt"))
    for sid in lee_samples:
        sample = f"sample_{sid}"
        baseline = must_exist(
            root / f"results/autocall2_locked_v1/lee2020/per_sample/{sid}/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"
        )

        cna = find_existing(
            root / f"results/const_edge_weight/lee2020/per_sample/{sample}",
            [
                "run.const1_leiden_k30_res2.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.autocall2_centerNone_const1_v1.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv",
            ],
        )
        add_row(rows, "Lee et al.", "lee2020", "colorectal", sample, "CNA", baseline, cna)

        for p in PATHWAYS:
            pert = must_exist(
                root / f"results/pathway_perturbation/lee2020/{sample}/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
            )
            add_row(rows, "Lee et al.", "lee2020", "colorectal", sample, p, baseline, pert)

    # ---------------- Olalekan ----------------
    olalekan_samples = read_sample_list(str(root / "datasets/olalekan_2021/splits_olalekan2021/logs/samples.txt"))
    for sid in olalekan_samples:
        sample = f"sample_{sid}"
        baseline = must_exist(
            root / f"results/autocall2_locked_v1/olalekan2021/per_sample/{sid}/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"
        )

        cna = find_existing(
            root / f"results/const_edge_weight/olalekan2021/per_sample/{sample}",
            [
                "run.const1_leiden_k30_res2.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.autocall2_centerNone_const1_v1.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv",
            ],
        )
        add_row(rows, "Olalekan et al.", "olalekan2021", "ovarian", sample, "CNA", baseline, cna)

        for p in PATHWAYS:
            pert = must_exist(
                root / f"results/pathway_perturbation/olalekan2021/{sample}/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
            )
            add_row(rows, "Olalekan et al.", "olalekan2021", "ovarian", sample, p, baseline, pert)

    # ---------------- Moncada ----------------
    for sid in MONCADA_SAMPLES:
        sample = sid
        baseline = must_exist(
            root / f"results/autocall2_locked_v1/moncada2020/per_sample/{sid}/run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv"
        )

        cna = find_existing(
            root / f"results/const_edge_weight/moncada2020/per_sample/sample_{sid}",
            [
                "run.const1_leiden_k30_res2.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.autocall2_centerNone_const1_v1.unsup_cluster_tumor_eval.per_cell.tsv",
                "run.autocall2_centerNone_v1.unsup_cluster_tumor_eval.per_cell.tsv",
            ],
        )
        add_row(rows, "Moncada et al.", "moncada2020", "pancreas", sample, "CNA", baseline, cna)

        for p in PATHWAYS:
            pert = must_exist(
                root / f"results/pathway_perturbation/moncada2020/{sid}/{p}/run.final2class_v1.unsup_cluster_tumor_eval.per_cell.tsv"
            )
            add_row(rows, "Moncada et al.", "moncada2020", "pancreas", sample, p, baseline, pert)

    df = pd.DataFrame(rows)

    dataset_order = ["Gao et al.", "Qian et al.", "Lee et al.", "Olalekan et al.", "Moncada et al."]
    pathway_order = ["CNA"] + PATHWAYS

    df["dataset"] = pd.Categorical(df["dataset"], categories=dataset_order, ordered=True)
    df["pathway"] = pd.Categorical(df["pathway"], categories=pathway_order, ordered=True)
    df = df.sort_values(["dataset", "sample", "pathway"]).reset_index(drop=True)

    out = Path(args.out_tsv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep="\t", index=False)

    print(f"[OK] wrote {out}")
    print(df.head(40).to_string(index=False))


if __name__ == "__main__":
    main()