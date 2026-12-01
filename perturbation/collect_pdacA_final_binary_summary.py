#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

PATHWAY_ORDER = [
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/pathway_null_pdacA_final_binary")
    ap.add_argument("--out_tsv", default="results/pathway_null_pdacA_final_binary/pdacA_final_binary_summary.tsv")
    args = ap.parse_args()

    root = Path(args.root)
    rows = []

    for pathway_dir in sorted(root.iterdir()):
        if not pathway_dir.is_dir():
            continue
        summary_json = pathway_dir / "summary.json"
        if not summary_json.exists():
            print(f"[WARN] missing: {summary_json}")
            continue
        with open(summary_json) as f:
            d = json.load(f)

        row = {
            "pathway_name": d.get("pathway_name"),
            "gene_count": d.get("gene_count"),
            "observed_ari": d.get("observed_ari"),
            "observed_score": d.get("observed_score"),
            "null_mean": d.get("null_mean"),
            "null_sd": d.get("null_sd"),
            "z_score": d.get("z_score"),
            "empirical_p_value": d.get("empirical_p_value"),
            "n_null": d.get("n_null"),
            "metric": d.get("metric"),
        }
        row["delta_vs_null_mean"] = (
            None if row["observed_score"] is None or row["null_mean"] is None
            else row["observed_score"] - row["null_mean"]
        )
        rows.append(row)

    if not rows:
        raise SystemExit("[FATAL] No summary.json files found.")

    df = pd.DataFrame(rows)
    df["pathway_name"] = pd.Categorical(df["pathway_name"], categories=PATHWAY_ORDER, ordered=True)
    df = df.sort_values(["pathway_name"]).reset_index(drop=True)

    out_tsv = Path(args.out_tsv)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_tsv, sep="\t", index=False)

    print(f"[OK] wrote: {out_tsv}")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()