#!/usr/bin/env python3
import csv
import json
import re
import statistics
from pathlib import Path

BASE = Path("gr_revision1/results/moncada2020_5seeds")
OUT = BASE / "summary"
OUT.mkdir(parents=True, exist_ok=True)

AUTO = {
    "full": "autocall2_centerNone_v1",
    "const_weight": "const1_leiden_k30_res2",
    "expr_only": "expronly_leiden_k30_res2",
    "feature_drop": "featdrop_topcorr_union_leiden_k30_res2",
}

OLD = {
    "full": Path("results/autocall2_locked_v1/moncada2020/per_sample"),
    "const_weight": Path("results/const_edge_weight/moncada2020/per_sample"),
    "expr_only": Path("results/ablation_expronly/moncada2020/per_sample"),
    "feature_drop": Path("results/ablation_feature_drop_topcorr/moncada2020/per_sample"),
}

LABELS = {
    "full": "Full model",
    "const_weight": "w/o CNA as edge weight",
    "expr_only": "w/o attention",
    "feature_drop": "Feature ablation",
}

SEEDS = [42, 43, 44, 45, 46]
SAMPLES = ["PDAC_A", "PDAC_B"]
EXPECTED_N = {"PDAC_A": 1590, "PDAC_B": 1257}
METRICS = ["precision", "recall", "f1", "acc"]

def paths(variant, sid, seed):
    if seed == 42:
        folder = OLD[variant] / (
            sid if variant == "full" else f"sample_{sid}"
        )
    else:
        folder = (
            BASE / sid / f"seed_{seed}"
            if variant == "full"
            else BASE / variant / sid / f"seed_{seed}"
        )
    prefix = folder / ("run." + AUTO[variant])
    return (
        Path(str(prefix) + ".unsup_cluster_tumor_eval.summary.txt"),
        Path(str(prefix) + ".meta.json"),
        folder / "run.meta.json",
    )

def read_result(variant, sid, seed):
    summary, call_meta, train_meta = paths(variant, sid, seed)

    for p in [summary, call_meta, train_meta]:
        if not p.is_file():
            raise FileNotFoundError(p)

    text = summary.read_text()
    numbers = {}

    for metric in METRICS:
        match = re.search(
            rf"\b{metric}\s*=\s*([0-9.]+)", text
        )
        if not match:
            raise ValueError(f"Missing {metric}: {summary}")
        numbers[metric] = float(match.group(1))

    count = re.search(
        r"cells_total_with_truth\s*=\s*(\d+)", text
    )
    if not count or int(count.group(1)) != EXPECTED_N[sid]:
        raise ValueError(f"Unexpected cell count: {summary}")

    confusion = re.search(
        r"TP FP FN TN\s*=\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)",
        text
    )
    if not confusion:
        raise ValueError(f"Missing confusion matrix: {summary}")

    tp, fp, fn, tn = map(int, confusion.groups())
    if tp + fp + fn + tn != EXPECTED_N[sid]:
        raise ValueError(f"Confusion matrix mismatch: {summary}")

    meta = json.loads(call_meta.read_text())
    if int(meta["seed"]) != seed:
        raise ValueError(f"Tumor-calling seed mismatch: {call_meta}")

    training = json.loads(train_meta.read_text())
    args = training["args"]

    expected = {
        "hidden1": 64,
        "hidden2": 16,
        "epochs": 1000,
        "lr": 0.001,
        "clusterer": "leiden",
        "latent_knn": 30,
        "resolution": 2.0,
        "zscore_features": True,
    }
    for key, value in expected.items():
        if args.get(key) != value:
            raise ValueError(
                f"Training configuration mismatch: {train_meta}: {key}"
            )

    if "seed" in args and int(args["seed"]) != seed:
        raise ValueError(f"Training seed mismatch: {train_meta}")
    if seed != 42 and "seed" not in args:
        raise ValueError(f"New run has no recorded seed: {train_meta}")

    calculated = {
        "precision": tp / (tp + fp) if tp + fp else 0.,
        "recall": tp / (tp + fn) if tp + fn else 0.,
        "f1": 2 * tp / (2 * tp + fp + fn)
               if 2 * tp + fp + fn else 0.,
        "acc": (tp + tn) / (tp + fp + fn + tn),
    }
    for key, value in calculated.items():
        if abs(value - numbers[key]) > 0.00011:
            raise ValueError(f"{key} inconsistent: {summary}")

    return {
        "variant": variant, "sample": sid, "seed": seed,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        **numbers
    }

rows = []
for variant in AUTO:
    for sid in SAMPLES:
        for seed in SEEDS:
            rows.append(read_result(variant, sid, seed))

with (OUT / "per_seed_metrics.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary_rows = []
aggregated = {}

for variant in AUTO:
    for sid in SAMPLES:
        group = [
            r for r in rows
            if r["variant"] == variant and r["sample"] == sid
        ]
        assert len(group) == 5

        item = {"variant": variant, "sample": sid, "n_seeds": 5}

        for metric in METRICS:
            values = [r[metric] for r in group]
            item[f"{metric}_mean"] = statistics.mean(values)
            item[f"{metric}_sd"] = statistics.stdev(values)

        summary_rows.append(item)
        aggregated[(variant, sid)] = item

with (OUT / "mean_sd_metrics.csv").open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(summary_rows[0])
    )
    writer.writeheader()
    writer.writerows(summary_rows)

def fmt(variant, sid, metric):
    x = aggregated[(variant, sid)]
    return (
        f'{x[metric + "_mean"]:.4f} '
        f'\\pm {x[metric + "_sd"]:.4f}'
    )

latex = [
    r"\begin{table*}[t!]",
    r"\centering",
    r"\small",
    r"\caption{Ablation analysis of DeepMalignant on the Moncada et al.\ dataset. "
    r"Precision, recall, and F1-score are reported as mean $\pm$ "
    r"sample standard deviation across five random seeds (42--46).}",
    r"\label{tab:ablation_moncada}",
    r"\begin{tabular}{lllllll}",
    r"\hline",
    r"Model variant & \multicolumn{3}{c}{PDAC\_A (1590 cells)} "
    r"& \multicolumn{3}{c}{PDAC\_B (1257 cells)} \\",
    r"\cline{2-7}",
    r"& Precision & Recall & F1 & Precision & Recall & F1 \\",
    r"\hline",
]

for variant in AUTO:
    row = [LABELS[variant]]
    for sid in SAMPLES:
        for metric in ["precision", "recall", "f1"]:
            row.append("$" + fmt(variant, sid, metric) + "$")
    latex.append(" & ".join(row) + r" \\")

latex += [
    r"\hline",
    r"\end{tabular}",
    r"\end{table*}",
]

(OUT / "table1_mean_sd.tex").write_text(
    "\n".join(latex) + "\n"
)

print("\n=== FIVE-SEED ABLATION RESULTS ===")
for variant in AUTO:
    print("\n", LABELS[variant])
    for sid in SAMPLES:
        print(
            sid,
            " | ".join(
                metric + ": " + fmt(variant, sid, metric)
                for metric in ["precision", "recall", "f1"]
            )
        )

print("\n=== LATEX TABLE ===")
print("\n".join(latex))
print("\nSaved to:", OUT)
