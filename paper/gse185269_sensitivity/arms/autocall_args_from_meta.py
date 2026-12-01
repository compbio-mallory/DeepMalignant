#!/usr/bin/env python3
"""
Print the exact CLI flags of the original GSE185269 autocall run (from its meta.json),
with output/input prefixes switched from the original run name to a new run name.
Usage: python autocall_args_from_meta.py META.json run_public_var002 arm_joint_s43
"""
import json, shlex, sys

meta_path, old, new = sys.argv[1:4]
args = json.load(open(meta_path))["args"]
must_switch = ["labels_tsv", "latent_tsv", "out_prefix"]
for k in must_switch:
    assert old in str(args[k]), f"{k}={args[k]} does not contain '{old}'"
out = []
for k, v in args.items():
    if isinstance(v, str) and old in v:
        v = v.replace(old, new)
    if isinstance(v, bool):
        if v:
            out.append(f"--{k}")
    elif v is not None:
        out += [f"--{k}", str(v)]
print(" ".join(shlex.quote(x) for x in out))
