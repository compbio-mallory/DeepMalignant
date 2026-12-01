from __future__ import annotations
import argparse
import json
import re


def read_master_lines(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return [x.strip() for x in f if x.strip()]


def strip_quotes(x: str) -> str:
    x = str(x).strip()
    if len(x) >= 2 and ((x[0] == '"' and x[-1] == '"') or (x[0] == "'" and x[-1] == "'")):
        x = x[1:-1]
    return x.strip()


def norm_gene(x: str) -> str:
    x = strip_quotes(x)
    x = x.split(".")[0]
    x = x.upper()
    return x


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


def normalize_gene_symbol(g: str) -> str:
    return strip_quotes(g.strip())


def read_pathway_genes(path: str) -> list[str]:
    genes = []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
        fmt = detect_format(header)

        if fmt == "cancersea":
            header_cols = header.rstrip("\n").split("\t")
            try:
                gene_idx = header_cols.index("GeneName")
            except ValueError:
                gene_idx = 1

            for line in f:
                if not line.strip():
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= gene_idx:
                    continue
                g = normalize_gene_symbol(parts[gene_idx])
                if g:
                    genes.append(g)

        elif fmt == "hallmark":
            for line in f:
                if not line.strip():
                    continue
                parts = line.rstrip("\n").split("\t")
                if not parts:
                    continue
                gene_field = parts[-1]
                for g in re.split(r",\s*", gene_field.strip()):
                    g = normalize_gene_symbol(g)
                    if g:
                        genes.append(g)

        else:
            maybe_gene = normalize_gene_symbol(header)
            if maybe_gene and "\t" not in header and " " not in header and maybe_gene.lower() != "genes":
                genes.append(maybe_gene)

            for line in f:
                line = line.strip()
                if not line:
                    continue
                g = normalize_gene_symbol(re.split(r"[\t ]+", line)[0])
                if g:
                    genes.append(g)

    return genes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master_sig", required=True)
    ap.add_argument("--pathway_genes", required=True)
    ap.add_argument("--out_sig", required=True)
    ap.add_argument("--out_meta", required=True)
    ap.add_argument("--pathway_name", required=True)
    args = ap.parse_args()

    master = read_master_lines(args.master_sig)
    pathway = read_pathway_genes(args.pathway_genes)

    master_norm = [norm_gene(g) for g in master]
    pathway_norm = set(norm_gene(g) for g in pathway)

    kept = []
    removed = []
    for g, gn in zip(master, master_norm):
        if gn in pathway_norm:
            removed.append(g)
        else:
            kept.append(g)

    with open(args.out_sig, "w", encoding="utf-8") as f:
        for g in kept:
            f.write(g + "\n")

    meta = {
        "pathway_name": args.pathway_name,
        "master_total": len(master),
        "pathway_file_total": len(pathway),
        "removed_from_master": len(removed),
        "kept_in_reduced_sig": len(kept),
        "removed_genes": removed,
    }

    with open(args.out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[OK] wrote: {args.out_sig}")
    print(f"[OK] wrote: {args.out_meta}")
    print(f"[INFO] pathway={args.pathway_name}")
    print(f"[INFO] master_total={len(master)}")
    print(f"[INFO] pathway_file_total={len(pathway)}")
    print(f"[INFO] removed_from_master={len(removed)}")
    print(f"[INFO] kept_in_reduced_sig={len(kept)}")


if __name__ == "__main__":
    main()