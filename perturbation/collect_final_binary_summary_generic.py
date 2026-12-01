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
    ap.add_argument("--root", required=True)
    ap.add_argument("--out_tsv", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    rows = []

    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        js = d / "summary.json"
        if not js.exists():
            print(f"[WARN] missing: {js}")
            continue
        with open(js) as f:
            x = json.load(f)

        row = {
            "pathway_name": x.get("pathway_name"),
            "gene_count": x.get("gene_count"),
            "observed_ari": x.get("observed_ari"),
            "observed_score": x.get("observed_score"),
            "null_mean": x.get("null_mean"),
            "null_sd": x.get("null_sd"),
            "z_score": x.get("z_score"),
            "empirical_p_value": x.get("empirical_p_value"),
            "n_null": x.get("n_null"),
            "metric": x.get("metric"),
        }
        row["delta_vs_null_mean"] = (
            None if row["observed_score"] is None or row["null_mean"] is None
            else row["observed_score"] - row["null_mean"]
        )
        rows.append(row)

    df = pd.DataFrame(rows)
    df["pathway_name"] = pd.Categorical(df["pathway_name"], categories=PATHWAY_ORDER, ordered=True)
    df = df.sort_values(["pathway_name"]).reset_index(drop=True)

    out = Path(args.out_tsv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep="\t", index=False)

    print(f"[OK] wrote: {out}")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()