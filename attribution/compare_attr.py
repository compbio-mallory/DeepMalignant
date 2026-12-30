#!/usr/bin/env python3
"""Gao attribution, v2 vs old: genes in the top-20 lists of >= 5 latent dimensions (DAVID input).

Writes gr_revision1/results/attribution_v2/gao2021/<SID>/david_genes_min5dims.txt and prints, per sample,
the new list, its overlap with the old list, and which genes named in the main text are still selected.
"""
import pandas as pd

NEW = "gr_revision1/results/attribution_v2/gao2021/{sid}"
OLD = "results/feature_ablation_prep/gao2021/per_sample/sample_{sid}"
MIN_DIMS = 5
TEXT_GENES = {  # genes named in the current Results paragraph
    "DCIS1": "HSP90AA1 TFF1 FKBP4 ESR1 CCND1 XBP1 CDK4 RAD21 YWHAZ MAD2L1 BIRC5",
    "TNBC1": "HSP90AB1 HSPA1A HSPA1B FKBP4",
    "TNBC2": "CDKN2A LGALS1 HDAC2 CTSD",
    "TNBC3": "CDKN2A MYBL2 NQO1 HMGA1 YWHAZ",
}


def selected(d):
    t = pd.read_csv(f"{d}/top20_gene_selection_frequency.tsv", sep="\t")
    gcol = next(c for c in t.columns if t[c].dtype == object)
    ncol = next(c for c in t.columns if pd.api.types.is_integer_dtype(t[c]))
    return t.loc[t[ncol] >= MIN_DIMS].sort_values(ncol, ascending=False)[[gcol, ncol]].rename(
        columns={gcol: "gene", ncol: "n_dims"})


for sid, named in TEXT_GENES.items():
    new, old = selected(NEW.format(sid=sid)), selected(OLD.format(sid=sid))
    ng, og = set(new.gene), set(old.gene)
    with open(f"{NEW.format(sid=sid)}/david_genes_min5dims.txt", "w") as f:
        f.write("\n".join(new.gene) + "\n")
    named = named.split()
    print(f"\n== {sid}: v2 {len(ng)} genes, old {len(og)} genes, shared {len(ng & og)}")
    print("   named in text, still selected:", [g for g in named if g in ng])
    print("   named in text, no longer selected:", [g for g in named if g not in ng])
    print("   v2 list:", " ".join(f"{g}({n})" for g, n in zip(new.gene, new.n_dims)))
