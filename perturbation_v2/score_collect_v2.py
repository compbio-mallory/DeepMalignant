#!/usr/bin/env python3
"""
Score the v2 perturbation runs with S = 1 - V(G,T_p)/V(G,T_0) and collect:

  scores/pathway_scores_v2.tsv     one row per sample x {CNA + 9 pathways}
                                   (columns used by combined_perturbation_plot:
                                    dataset_key, sample, pathway, score)
  null_summary/<ds>/<sid>/<pathway>/{summary.json,null_scores.tsv}
                                   (layout read by the plot's E-H panels)

T_0 = v2 seed-42 run, tied caller.  CNA arm = v2const seed-42 run, tied caller.
"""
import argparse, json, os, sys, glob
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_perturbation_gt_v2 import load, score
from prep_perturbation_v2 import PATHWAYS, NULL_SAMPLES

TAG = "autocall2_tied"
PC = f"run.{TAG}.unsup_cluster_tumor_eval.per_cell.tsv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2_manifest", required=True)
    ap.add_argument("--v2_root", default="gr_revision1/results/v2_all")
    ap.add_argument("--v2const_root", default="gr_revision1/results/v2const_all")
    ap.add_argument("--out_root", default="gr_revision1/results/perturbation_v2")
    ap.add_argument("--seed", default="42")
    a = ap.parse_args()

    rows = [l.rstrip("\n").split("\t") for l in open(a.v2_manifest) if l.strip()][1:]
    recs, missing = [], []
    base_cache = {}
    for ds, sid, *_ in rows:
        bpath = os.path.join(a.v2_root, ds, sid, f"seed_{a.seed}", PC)
        if not os.path.exists(bpath):
            missing.append(bpath); continue
        base = load(bpath, need_truth=True)
        base_cache[(ds, sid)] = base
        arms = [("CNA", "NA", os.path.join(a.v2const_root, ds, sid, f"seed_{a.seed}", PC))]
        arms += [(p, k, os.path.join(a.out_root, "observed", ds, sid, p, PC)) for p, _, k in PATHWAYS]
        for pw, k, ppath in arms:
            r = {"dataset_key": ds, "sample": sid, "pathway": pw, "gene_count": k}
            if os.path.exists(ppath):
                r.update(score(base, load(ppath)))
            else:
                missing.append(ppath); r["score"] = np.nan
            recs.append(r)
    df = pd.DataFrame(recs)
    os.makedirs(os.path.join(a.out_root, "scores"), exist_ok=True)
    out_tsv = os.path.join(a.out_root, "scores", "pathway_scores_v2.tsv")
    df.to_csv(out_tsv, sep="\t", index=False)
    print(f"[OK] {out_tsv}: {df['score'].notna().sum()}/{len(df)} scored")

    # null model summaries
    for ds, sid in NULL_SAMPLES:
        base = base_cache.get((ds, sid))
        if base is None:
            continue
        for pw, _, k in PATHWAYS:
            obs_p = os.path.join(a.out_root, "observed", ds, sid, pw, PC)
            nulls = sorted(glob.glob(os.path.join(a.out_root, "null", ds, sid, pw, "rand_*", PC)))
            if not os.path.exists(obs_p) or not nulls:
                missing.append(f"null {ds} {sid} {pw}: obs={os.path.exists(obs_p)} n_null={len(nulls)}")
                continue
            obs = score(base, load(obs_p))
            nd = pd.DataFrame([{"null_run": p, **score(base, load(p))} for p in nulls])
            ns = nd["score"].dropna().values
            mu, sd = float(np.mean(ns)), float(np.std(ns, ddof=1)) if len(ns) > 1 else 0.0
            summ = {"pathway_name": pw, "gene_count": k,
                    "metric": "S = 1 - V(G,T_p)/V(G,T_0), final tumor/normal labels",
                    **obs, "observed_score": obs["score"], "null_mean": mu, "null_sd": sd,
                    "n_null": int(len(ns)),
                    "z_score": (obs["score"] - mu) / sd if sd > 0 else None,
                    "empirical_p_value": float((1 + np.sum(ns >= obs["score"])) / (len(ns) + 1)),
                    "delta_vs_null_mean": obs["score"] - mu}
            od = os.path.join(a.out_root, "null_summary", ds, sid, pw)
            os.makedirs(od, exist_ok=True)
            nd.to_csv(os.path.join(od, "null_scores.tsv"), sep="\t", index=False)
            with open(os.path.join(od, "summary.json"), "w") as f:
                json.dump(summ, f, indent=2)
            print(f"[NULL] {sid:7s} {pw:34s} obs={obs['score']:+.3f} null={mu:+.3f}+-{sd:.3f} "
                  f"n={len(ns)} p={summ['empirical_p_value']:.3f}")

    # compact overview to paste back
    pd.set_option("display.width", 250)
    order = ["CNA"] + [p for p, _, _ in PATHWAYS]
    med = df.pivot_table(index="pathway", columns="dataset_key", values="score", aggfunc="median")
    print("\n=== median S per dataset (v2, tied) ===")
    print(med.reindex(order).round(3).to_string())
    neg = df[df["score"] < 0]
    print(f"\n[INFO] negative S: {len(neg)} of {df['score'].notna().sum()} "
          f"(min {df['score'].min():.3f})")
    if missing:
        print(f"\n[WARN] {len(missing)} missing inputs, first 10:")
        for m in missing[:10]:
            print("   ", m)


if __name__ == "__main__":
    main()
