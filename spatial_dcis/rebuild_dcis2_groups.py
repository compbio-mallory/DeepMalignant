#!/usr/bin/env python
"""Rebuild the Fig. 6 DCIS2 spot groups from new DeepMalignant calls.

RCTD dominant cell type (unchanged) + new DeepMalignant tumor/normal call:
  Epithelial & tumor  -> Epithelial_tumor
  Epithelial & normal -> Epithelial_normal
  other RCTD types    -> unchanged (Fibroblast, Myeloid, ...)
Epithelial spots without a DeepMalignant call (no CNA) are dropped, as in the original.
Writes a TSV in the same format as pankaj/dcis2_COMMOT_final_celltype_annotation.tsv
and prints how the groups changed versus the published (old-model) annotation.
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--rctd", required=True, help="dcis2_RCTD_celltype_annotation.tsv")
ap.add_argument("--old", required=True, help="dcis2_COMMOT_final_celltype_annotation.tsv (published)")
ap.add_argument("--per_cell", required=True, help="new run.<TAG>.per_cell.tsv")
ap.add_argument("--tumor_clusters", required=True, help="new run.<TAG>.tumor_clusters.txt")
ap.add_argument("--out", required=True)
a = ap.parse_args()

rctd = pd.read_csv(a.rctd, sep="\t", index_col=0)
pc = pd.read_csv(a.per_cell, sep="\t", index_col=0)
tumor = {int(x) for x in open(a.tumor_clusters).read().split()}
call = pd.Series(["tumor" if c in tumor else "normal" for c in pc["cluster"]], index=pc.index.astype(str))
print(f"new DeepMalignant: {len(call)} spots, {(call == 'tumor').sum()} tumor, tumor clusters {sorted(tumor)}")

rctd.index = rctd.index.astype(str)
ct = rctd["rctd_celltype"].astype(str)
epi = ct == "Epithelial"
has = rctd.index.isin(call.index)
out = rctd.copy()
out["epithelial_status"] = ""
out["ccc_group"] = ""
out["commot_celltype"] = ct
c = call.reindex(rctd.index)
out.loc[epi & (c == "tumor"), ["epithelial_status", "ccc_group", "commot_celltype"]] = ["Epithelial_malignant", "malignant", "Epithelial_tumor"]
out.loc[epi & (c == "normal"), ["epithelial_status", "ccc_group", "commot_celltype"]] = ["Epithelial_normal", "normal", "Epithelial_normal"]
out = out[~(epi & ~has)]
out = out[["rctd_celltype", "rctd_max_weight", "epithelial_status", "ccc_group", "commot_celltype"]]
out.index.name = "barcode"
out.to_csv(a.out, sep="\t")
print(f"dropped {int((epi & ~has).sum())} epithelial spots without a DeepMalignant call")
print("\nnew groups:\n" + out["commot_celltype"].value_counts().to_string())

old = pd.read_csv(a.old, sep="\t", index_col=0)["commot_celltype"]
old.index = old.index.astype(str)
both = out.index.intersection(old.index)
print("\nold (rows) vs new (columns), shared spots:")
print(pd.crosstab(old.loc[both], out.loc[both, "commot_celltype"]).to_string())
e = both[old.loc[both].str.startswith("Epithelial") & out.loc[both, "commot_celltype"].str.startswith("Epithelial")]
print(f"\nepithelial tumor/normal agreement old vs new: {(old.loc[e] == out.loc[e, 'commot_celltype']).mean():.1%} of {len(e)} spots")
print(f"wrote {a.out}")
