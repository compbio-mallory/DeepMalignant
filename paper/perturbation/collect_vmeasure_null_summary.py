#!/usr/bin/env python3
from pathlib import Path
import json
import pandas as pd
import argparse

ORDER = [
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

    rows = []
    root = Path(args.root)
    for p in ORDER:
        js = root / p / "summary.json"
        if js.exists():
            with open(js) as f:
                d = json.load(f)
            rows.append(d)

    df = pd.DataFrame(rows)
    if "pathway_name" in df.columns:
        df["pathway_name"] = pd.Categorical(df["pathway_name"], ORDER, ordered=True)
        df = df.sort_values("pathway_name")

    out = Path(args.out_tsv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep="\t", index=False)
    print(f"[OK] wrote {out}")

if __name__ == "__main__":
    main()