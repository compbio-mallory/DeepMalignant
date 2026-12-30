"""Table 3 (Moncada ablation): mean +- sample SD over seeds 42-46, v2 model, tied-GMM tumor calling."""
import os, re
import numpy as np, pandas as pd

ROOT = "/gpfs/research/fangroup/pb25e/malignant"
os.chdir(ROOT)
TAG = "autocall2_tied"
SEEDS = [42, 43, 44, 45, 46]


def path(variant, sid, seed):
    if variant == "Full model":
        return f"gr_revision1/results/v2_all/moncada2020/{sid}/seed_{seed}/run"
    if variant == "w/o CNA as edge weight":
        return f"gr_revision1/results/v2const_all/moncada2020/{sid}/seed_{seed}/run"
    if variant == "w/o attention":
        return (f"results/ablation_expronly/moncada2020/per_sample/sample_{sid}/run" if seed == 42
                else f"gr_revision1/results/moncada2020_5seeds/expr_only/{sid}/seed_{seed}/run")
    if variant == "Feature ablation":
        return f"gr_revision1/results/v2_featdrop/moncada2020/{sid}/seed_{seed}/run"


rows = []
for variant in ["Full model", "w/o CNA as edge weight", "w/o attention", "Feature ablation"]:
    for sid in ["PDAC_A", "PDAC_B"]:
        vals = []
        for seed in SEEDS:
            f = f"{path(variant, sid, seed)}.{TAG}.unsup_cluster_tumor_eval.summary.txt"
            if os.path.isfile(f):
                m = dict(re.findall(r"(precision|recall|f1)=([0-9.]+)", open(f).read()))
                vals.append([float(m["precision"]), float(m["recall"]), float(m["f1"])])
            else:
                print(f"[missing] {f}")
        a = np.array(vals) if vals else np.full((1, 3), np.nan)
        rows.append(dict(variant=variant, sample=sid, n=len(vals),
                         **{f"{k}_mean": a[:, i].mean() for i, k in enumerate(["precision", "recall", "f1"])},
                         **{f"{k}_sd": a[:, i].std(ddof=1) if len(vals) > 1 else np.nan
                            for i, k in enumerate(["precision", "recall", "f1"])}))
df = pd.DataFrame(rows)
out = "gr_revision1/results/v2_all/table3_moncada_ablation_v2_tied.tsv"
df.to_csv(out, sep="\t", index=False, float_format="%.4f")
pd.set_option("display.width", 200)
print(df.round(4).to_string(index=False))

print("\n% LaTeX rows (Precision, Recall, F1 for PDAC_A then PDAC_B)")
for variant in df.variant.unique():
    cells = []
    for sid in ["PDAC_A", "PDAC_B"]:
        r = df[(df.variant == variant) & (df["sample"] == sid)].iloc[0]
        cells += [f"${r[k + '_mean']:.4f} \\pm {r[k + '_sd']:.4f}$" for k in ("precision", "recall", "f1")]
    print(f"{variant}\n  & " + "\n  & ".join(cells) + " \\\\")
print(f"\nwrote {out}")
