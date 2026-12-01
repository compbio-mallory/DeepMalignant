#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import random

def read_lines(path):
    with open(path) as f:
        return [x.strip() for x in f if x.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master_sig", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_sig", required=True)
    ap.add_argument("--out_meta", required=True)
    args = ap.parse_args()

    master = read_lines(args.master_sig)
    master = list(dict.fromkeys(master))

    if args.k <= 0 or args.k >= len(master):
        raise ValueError(f"k must be between 1 and {len(master)-1}, got {args.k}")

    rng = random.Random(args.seed)
    removed = sorted(rng.sample(master, args.k))
    removed_set = set(removed)
    kept = [g for g in master if g not in removed_set]

    with open(args.out_sig, "w") as f:
        for g in kept:
            f.write(g + "\n")

    meta = {
        "mode": "random_null_same_k",
        "master_total": len(master),
        "removed_from_master": len(removed),
        "kept_in_reduced_sig": len(kept),
        "removed_genes": removed,
        "seed": args.seed,
        "k": args.k,
    }
    with open(args.out_meta, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[OK] wrote: {args.out_sig}")
    print(f"[OK] wrote: {args.out_meta}")
    print(f"[INFO] removed={len(removed)} kept={len(kept)} seed={args.seed}")

if __name__ == "__main__":
    main()