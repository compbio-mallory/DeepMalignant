#!/usr/bin/env python3
"""
Create train_seeded.py from the PUBLIC train.py with exactly one functional change:
the hard-coded `seed = 42` becomes a `--seed` argument (default 42).

The copy lives OUTSIDE the public repo; run it with PYTHONPATH=<public repo> so that
models.py / gat_conv.py / utils.py are imported from the released code.
Validation (done in the SLURM script): seed 42 must reproduce run_public_var002 byte-for-byte.
"""
import argparse, difflib, hashlib
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="/gpfs/research/fangroup/pb25e/malignant/gr_revision1/external/DeepMalignant_github/train.py")
ap.add_argument("--dst", default="/gpfs/research/fangroup/pb25e/malignant/gr_revision1/revision_trainers/train_seeded.py")
a = ap.parse_args()

src = Path(a.src).read_text()
OLD_ARGS = "    args = ap.parse_args()\n"
OLD_SEED = "    seed = 42\n"
assert src.count(OLD_ARGS) == 1, f"expected one '{OLD_ARGS.strip()}', found {src.count(OLD_ARGS)}"
assert src.count(OLD_SEED) == 1, f"expected one '{OLD_SEED.strip()}', found {src.count(OLD_SEED)}"
assert "--seed" not in src, "train.py already has --seed"

new = src.replace(OLD_ARGS,
    '    ap.add_argument("--seed", type=int, default=42)  # revision: only change vs public train.py\n' + OLD_ARGS)
new = new.replace(OLD_SEED, "    seed = int(args.seed)\n")

diff = list(difflib.unified_diff(src.splitlines(), new.splitlines(), "public/train.py", "train_seeded.py", lineterm="", n=0))
changed = [l for l in diff if l[:1] in "+-" and not l.startswith(("+++", "---"))]
assert len(changed) == 3, f"unexpected diff size: {changed}"   # 1 added arg line, seed line -/+
dst = Path(a.dst); dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(new)
print("\n".join(diff))
print(f"\nwrote {dst}\nsrc sha256 {hashlib.sha256(src.encode()).hexdigest()[:16]}  dst sha256 {hashlib.sha256(new.encode()).hexdigest()[:16]}")
