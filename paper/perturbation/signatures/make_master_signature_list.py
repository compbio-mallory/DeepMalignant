#!/usr/bin/env python3
"""
Make one master gene list (one gene per line, unique) from all signature .txt files
in the current directory.

Handles:
1) CancerSEA format: header includes "EnsembleID\tGeneName"  -> uses GeneName column
2) Hallmark/pathway format: header includes "... \tGenes"    -> splits last column by commas
3) Fallback: treats file as one-gene-per-line (first token per line)

Skips: list_of_signatures.txt
Output: master_signature_genes_unique.txt
"""

from __future__ import annotations
import os
import re
from pathlib import Path


SKIP_FILES = {"list_of_signatures.txt"}
OUTPUT_FILE = "master_signature_genes_unique.txt"


def detect_format(header_line: str) -> str:
    header = header_line.strip()
    if not header:
        return "fallback"
    cols = header.split("\t")
    if "GeneName" in cols:
        return "cancersea"
    if "Genes" in cols:
        return "hallmark"
    return "fallback"


def normalize_gene(g: str) -> str:
    # Remove surrounding whitespace and stray quotes
    g = g.strip().strip('"').strip("'")
    return g


def parse_file(path: Path) -> set[str]:
    genes: set[str] = set()

    with path.open("r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
        fmt = detect_format(header)

        if fmt == "cancersea":
            header_cols = header.rstrip("\n").split("\t")
            try:
                gene_idx = header_cols.index("GeneName")
            except ValueError:
                gene_idx = 1  # safe fallback

            for line in f:
                if not line.strip():
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= gene_idx:
                    continue
                g = normalize_gene(parts[gene_idx])
                if g:
                    genes.add(g)

        elif fmt == "hallmark":
            # genes are in the last column, comma-separated
            for line in f:
                if not line.strip():
                    continue
                parts = line.rstrip("\n").split("\t")
                if not parts:
                    continue
                gene_field = parts[-1]
                # split on commas with optional whitespace
                for g in re.split(r",\s*", gene_field.strip()):
                    g = normalize_gene(g)
                    if g:
                        genes.add(g)

        else:
            # fallback: assume one gene per line (or first token on each line)
            # skip a possible header-like first line already consumed
            # If header is actually a gene, include it.
            maybe_gene = normalize_gene(header)
            if maybe_gene and "\t" not in header and " " not in header and maybe_gene.lower() != "genes":
                genes.add(maybe_gene)

            for line in f:
                line = line.strip()
                if not line:
                    continue
                # take first token (space or tab separated)
                g = normalize_gene(re.split(r"[\t ]+", line)[0])
                if g:
                    genes.add(g)

    return genes


def main() -> None:
    here = Path(".").resolve()
    all_genes: set[str] = set()
    used_files = []

    for p in sorted(here.glob("*.txt")):
        if p.name in SKIP_FILES:
            continue
        if p.stat().st_size == 0:
            continue

        gset = parse_file(p)
        if gset:
            all_genes.update(gset)
            used_files.append((p.name, len(gset)))

    out_path = here / OUTPUT_FILE
    with out_path.open("w", encoding="utf-8") as out:
        for g in sorted(all_genes):
            out.write(g + "\n")

    print(f"Wrote {len(all_genes):,} unique genes to: {out_path}")
    if used_files:
        print("Parsed files:")
        for name, n in used_files:
            print(f"  - {name}: {n:,} genes")


if __name__ == "__main__":
    main()
