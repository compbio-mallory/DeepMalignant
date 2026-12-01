#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


SUMMARY_SUFFIX = ".unsup_cluster_tumor_eval.summary.txt"
TRAIN_META_NAME = "ht_run.meta.json"


def safe_float(x: Any):
    try:
        if x is None:
            return None
        s = str(x).strip()
        if s.lower() in {"nan", "none", ""}:
            return None
        return float(s)
    except Exception:
        return None


def safe_int(x: Any):
    try:
        if x is None:
            return None
        s = str(x).strip()
        if s.lower() in {"nan", "none", ""}:
            return None
        return int(float(s))
    except Exception:
        return None


def parse_summary_text(summary_path: Path) -> dict[str, Any]:
    """
    Parse metrics from eval summary txt in a robust way.
    Supports lines like:
      precision: 0.7439
      recall=1.0
      f1 0.8532
      TP: 1101
    """
    text = summary_path.read_text(errors="ignore")
    out: dict[str, Any] = {}

    patterns = {
        "tp": r"\bTP\b\s*[:=]?\s*([-+]?[\d.]+(?:e[-+]?\d+)?)",
        "fp": r"\bFP\b\s*[:=]?\s*([-+]?[\d.]+(?:e[-+]?\d+)?)",
        "fn": r"\bFN\b\s*[:=]?\s*([-+]?[\d.]+(?:e[-+]?\d+)?)",
        "tn": r"\bTN\b\s*[:=]?\s*([-+]?[\d.]+(?:e[-+]?\d+)?)",
        "precision": r"\bprecision\b\s*[:=]?\s*([-+]?(?:nan|[\d.]+(?:e[-+]?\d+)?))",
        "recall": r"\brecall\b\s*[:=]?\s*([-+]?(?:nan|[\d.]+(?:e[-+]?\d+)?))",
        "f1": r"\bf1\b\s*[:=]?\s*([-+]?(?:nan|[\d.]+(?:e[-+]?\d+)?))",
        "accuracy": r"\baccuracy\b\s*[:=]?\s*([-+]?(?:nan|[\d.]+(?:e[-+]?\d+)?))",
    }

    for key, pat in patterns.items():
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            val = m.group(1)
            if key in {"tp", "fp", "fn", "tn"}:
                out[key] = safe_int(val)
            else:
                out[key] = safe_float(val)

    return out


def load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def infer_sweep_type(setting_tag: str) -> str:
    if "ht_heads_" in setting_tag:
        return "heads"
    if "ht_lr_" in setting_tag:
        return "learning_rate"
    if "ht_h2_" in setting_tag:
        return "latent_dim"
    if "ht_base_" in setting_tag:
        return "baseline"
    return "unknown"


def parse_setting_tag(setting_tag: str) -> dict[str, Any]:
    """
    Parse config values from folder tag as fallback / explicit record.
    Examples:
      ht_base_h1_64_h2_16_lr_1e-3_do_0.4
      ht_lr_1e-4_h1_64_h2_16_do_0.4
      ht_h2_32_h1_64_lr_1e-3_do_0.4
      ht_heads_2_h1_64_h2_16_lr_1e-3_do_0.4
    """
    out: dict[str, Any] = {
        "setting_tag": setting_tag,
        "sweep_type": infer_sweep_type(setting_tag),
    }

    m = re.search(r"_h1_(\d+)", setting_tag)
    if m:
        out["hidden1"] = safe_int(m.group(1))

    m = re.search(r"_h2_(\d+)", setting_tag)
    if m:
        out["hidden2"] = safe_int(m.group(1))

    m = re.search(r"_heads_(\d+)", setting_tag)
    if m:
        out["heads"] = safe_int(m.group(1))
    else:
        out["heads"] = 1

    m = re.search(r"_lr_([0-9eE.+-]+)", setting_tag)
    if m:
        out["lr"] = safe_float(m.group(1))

    m = re.search(r"_do_([0-9.]+)", setting_tag)
    if m:
        out["dropout"] = safe_float(m.group(1))

    return out


def build_record(summary_path: Path) -> dict[str, Any]:
    # expected layout:
    # .../gao2021/per_sample/sample_<SID>/<SETTING_TAG>/ht_run.ht_autocall...summary.txt
    setting_dir = summary_path.parent
    setting_tag = setting_dir.name
    sample_dir = setting_dir.parent
    sample_name = sample_dir.name
    dataset = "gao2021"

    rec: dict[str, Any] = {
        "dataset": dataset,
        "sample_dir": sample_name,
        "sample": sample_name.replace("sample_", ""),
        "setting_tag": setting_tag,
        "summary_path": str(summary_path),
    }

    rec.update(parse_setting_tag(setting_tag))
    rec.update(parse_summary_text(summary_path))

    train_meta = load_json_if_exists(setting_dir / TRAIN_META_NAME)
    args = train_meta.get("args", {}) if isinstance(train_meta.get("args", {}), dict) else {}
    best_cluster_info = (
        train_meta.get("best_cluster_info", {})
        if isinstance(train_meta.get("best_cluster_info", {}), dict)
        else {}
    )

    rec["meta_path"] = str(setting_dir / TRAIN_META_NAME) if (setting_dir / TRAIN_META_NAME).exists() else None
    rec["best_silhouette"] = safe_float(train_meta.get("best_silhouette"))
    rec["n_clusters_best"] = safe_int(train_meta.get("n_clusters_best"))

    # Prefer actual args from meta when present
    rec["hidden1"] = safe_int(args.get("hidden1", rec.get("hidden1")))
    rec["hidden2"] = safe_int(args.get("hidden2", rec.get("hidden2")))
    rec["heads"] = safe_int(args.get("heads", rec.get("heads", 1)))
    rec["lr"] = safe_float(args.get("lr", rec.get("lr")))
    rec["dropout"] = safe_float(args.get("dropout", rec.get("dropout")))

    rec["epochs"] = safe_int(args.get("epochs"))
    rec["clusterer"] = args.get("clusterer")
    rec["latent_knn"] = safe_int(args.get("latent_knn"))
    rec["latent_metric"] = args.get("latent_metric")
    rec["latent_weight_mode"] = args.get("latent_weight_mode")
    rec["resolution"] = safe_float(args.get("resolution"))
    rec["lambda_contrast"] = safe_float(args.get("lambda_contrast"))
    rec["temperature"] = safe_float(args.get("temperature"))
    rec["n_neg"] = safe_int(args.get("n_neg"))
    rec["lambda_l2"] = safe_float(args.get("lambda_l2"))
    rec["zscore_features"] = args.get("zscore_features")

    rec["cluster_backend"] = best_cluster_info.get("backend")
    rec["latent_edges"] = safe_int(best_cluster_info.get("latent_edges"))

    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        default="/gpfs/research/fangroup/pb25e/malignant/results/hyperparameter_tuning/gao2021/per_sample",
        help="Root folder containing sample_<SID>/<SETTING_TAG>/...",
    )
    ap.add_argument(
        "--out_tsv",
        default="/gpfs/research/fangroup/pb25e/malignant/results/hyperparameter_tuning/gao2021/ht_results_aggregated.tsv",
        help="Output TSV path.",
    )
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")

    summary_files = sorted(root.rglob(f"*{SUMMARY_SUFFIX}"))
    if not summary_files:
        raise RuntimeError(f"No summary files found under: {root}")

    records = [build_record(p) for p in summary_files]
    df = pd.DataFrame(records)

    preferred_cols = [
        "dataset",
        "sample",
        "setting_tag",
        "sweep_type",
        "hidden1",
        "hidden2",
        "heads",
        "lr",
        "dropout",
        "epochs",
        "clusterer",
        "latent_knn",
        "latent_metric",
        "latent_weight_mode",
        "resolution",
        "lambda_contrast",
        "temperature",
        "n_neg",
        "lambda_l2",
        "zscore_features",
        "best_silhouette",
        "n_clusters_best",
        "cluster_backend",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "summary_path",
        "meta_path",
    ]

    cols = [c for c in preferred_cols if c in df.columns] + [c for c in df.columns if c not in preferred_cols]
    df = df[cols].sort_values(["sample", "sweep_type", "setting_tag"]).reset_index(drop=True)

    out_path = Path(args.out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, sep="\t", index=False)

    print(f"[OK] Wrote {len(df)} rows to: {out_path}")
    print(df[["sample", "setting_tag", "precision", "recall", "f1"]].to_string(index=False))


if __name__ == "__main__":
    main()