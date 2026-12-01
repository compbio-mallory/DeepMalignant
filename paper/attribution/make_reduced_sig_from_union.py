from __future__ import annotations
import argparse


def read_lines(path: str) -> list[str]:
    with open(path, "r") as f:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master_sig", required=True, help="Original master signature gene list")
    ap.add_argument("--remove_genes", required=True, help="Union genes to remove")
    ap.add_argument("--out_sig", required=True, help="Reduced signature file to write")
    args = ap.parse_args()

    master = read_lines(args.master_sig)
    remove = read_lines(args.remove_genes)

    remove_norm = set(norm_gene(g) for g in remove)

    kept = []
    removed = []
    for g in master:
        if norm_gene(g) in remove_norm:
            removed.append(g)
        else:
            kept.append(g)

    with open(args.out_sig, "w") as f:
        for g in kept:
            f.write(g + "\n")

    print(f"[OK] wrote: {args.out_sig}")
    print(f"[INFO] master_total={len(master)}")
    print(f"[INFO] remove_list_total={len(remove)}")
    print(f"[INFO] removed_from_master={len(removed)}")
    print(f"[INFO] kept_in_reduced_sig={len(kept)}")


if __name__ == "__main__":
    main()