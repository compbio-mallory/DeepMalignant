#!/usr/bin/env python3
"""
Create train_seeded_attn.py = train_seeded.py + a READ-ONLY attention diagnostic.

What the hook does (no TF ops, no RNG use, training untouched):
  * on checkpoint epochs, BEFORE train_step, copy conv1/conv2 weights to numpy
    (these are the weights that produce that epoch's latent);
  * when a new best-silhouette checkpoint is chosen, reconstruct conv1 attention in numpy
    exactly as public gat_conv.py computes it (dense softmax over all N cells), rebuild the
    latent from it, and check it against the trainer's own latent (recon_max_abs_diff);
  * write {out_prefix}.attention_stats.json at the end.
Validation: seed 42 latent/labels must still equal run_public_var002 byte-for-byte.
"""
import argparse
from pathlib import Path

HOOK = r'''

# ---------------- revision: read-only attention diagnostic (numpy only) ----------------
def _snapshot_weights(model):
    c1, c2 = model.conv1, model.conv2
    return {"K1": c1.kernel.numpy().astype(np.float64),
            "a_src": c1.attention_kernel_src.numpy().reshape(-1).astype(np.float64),
            "a_dst": c1.attention_kernel_dst.numpy().reshape(-1).astype(np.float64),
            "K2": c2.kernel.numpy().astype(np.float64),
            "slope": float(c1.negative_slope)}


def _attention_stats(snap, X, A, Z_trainer):
    """Mirror of public gat_conv.py (heads=1): s_ij = a_src.x~_i + a_dst.x~_j on stored edges,
    times w_ij, LeakyReLU, softmax over ALL N columns (non-edges have logit 0), dense matmul."""
    from scipy.stats import spearmanr
    X = np.asarray(X, dtype=np.float64)
    N = X.shape[0]
    Xt = X @ snap["K1"]
    s_src, s_dst = Xt @ snap["a_src"], Xt @ snap["a_dst"]
    C = A.tocoo()
    r, c, w = C.row, C.col, C.data.astype(np.float64)
    s_e = s_src[r] + s_dst[c]
    lrelu = lambda v: np.where(v > 0, v, snap["slope"] * v)
    elu = lambda v: np.where(v > 0, v, np.expm1(np.minimum(v, 0)))
    deg = np.bincount(r, minlength=N)

    stats = {"n_cells": int(N), "n_stored_edges": int(len(r)), "self_loops": int(np.sum(r == c)),
             "degree_median": float(np.median(deg)),
             "uniform_edge_mass_median": float(np.median(deg / N)),
             "frac_edges_negative_raw_score": float(np.mean(s_e < 0)),
             "raw_score_edges_q": [float(x) for x in np.quantile(s_e, [0.05, 0.5, 0.95])]}

    for name, ww in (("cna_weights", w), ("constant_1", np.ones_like(w))):
        L = np.zeros((N, N))
        L[r, c] = lrelu(s_e * ww)
        L -= L.max(axis=1, keepdims=True)
        E = np.exp(L)
        alpha = E / E.sum(axis=1, keepdims=True)
        edge_mass = alpha[r, c]
        mass = np.bincount(r, weights=edge_mass, minlength=N)
        d = {"edge_mass_median": float(np.median(mass)), "edge_mass_mean": float(np.mean(mass)),
             "edge_mass_q10_q90": [float(np.quantile(mass, 0.1)), float(np.quantile(mass, 0.9))],
             "frac_cells_edge_mass_below_0.5": float(np.mean(mass < 0.5))}
        if name == "cna_weights":
            neg, pos = s_e < 0, s_e > 0
            d["spearman_alpha_vs_w_all_edges"] = float(spearmanr(edge_mass, w).correlation)
            if neg.sum() > 2:
                d["spearman_alpha_vs_w_negative_score_edges"] = float(spearmanr(edge_mass[neg], w[neg]).correlation)
            if pos.sum() > 2:
                d["spearman_alpha_vs_w_positive_score_edges"] = float(spearmanr(edge_mass[pos], w[pos]).correlation)
            Z_hat = elu(alpha @ Xt) @ snap["K2"]          # conv1 (elu) -> conv2 (linear)
            d["recon_max_abs_diff_vs_trainer_latent"] = float(np.max(np.abs(Z_hat - Z_trainer)))
            d["latent_scale_max_abs"] = float(np.max(np.abs(Z_trainer)))
        stats[name] = d
    return stats
# ---------------- end revision hook ----------------
'''

ap = argparse.ArgumentParser()
R = "/gpfs/research/fangroup/pb25e/malignant/gr_revision1/revision_trainers/"
ap.add_argument("--src", default=R + "train_seeded.py")
ap.add_argument("--dst", default=R + "train_seeded_attn.py")
a = ap.parse_args()
s = Path(a.src).read_text()

edits = [
    ("def main():\n", HOOK.lstrip("\n") + "\n\ndef main():\n"),
    ("    best_cluster_info = None\n", "    best_cluster_info = None\n    best_attn_stats = None\n    _snap = None\n"),
    ("        loss, mse, c_loss, latent = train_step()\n",
     "        if ep % 10 == 0 or ep == args.epochs - 1:\n"
     "            _snap = _snapshot_weights(model)\n"
     "        loss, mse, c_loss, latent = train_step()\n"),
    ("                best_cluster_info = cl_info\n",
     "                best_cluster_info = cl_info\n"
     "                best_attn_stats = _attention_stats(_snap, X_np, A, Z)\n"
     "                best_attn_stats['epoch'] = int(ep)\n"),
    ('    np.savetxt(f"{args.out_prefix}.latent.tsv", best_latent, delimiter="\\t")\n',
     '    import json as _json\n'
     '    with open(f"{args.out_prefix}.attention_stats.json", "w") as _f:\n'
     '        _json.dump(best_attn_stats, _f, indent=2)\n'
     '    np.savetxt(f"{args.out_prefix}.latent.tsv", best_latent, delimiter="\\t")\n'),
]
for old, new in edits:
    n = s.count(old)
    assert n == 1, f"anchor found {n} times: {old!r}"
    s = s.replace(old, new)
Path(a.dst).write_text(s)
print("wrote", a.dst)
