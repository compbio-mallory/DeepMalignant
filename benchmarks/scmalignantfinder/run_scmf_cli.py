#!/usr/bin/env python3
import argparse
import importlib.util
import site
from pathlib import Path

def load_scmf_classifier():
    # Bypass scMalignantFinder/__init__.py (avoids squidpy/spatialdata import chain)
    spaths = [Path(p) for p in site.getsitepackages()]
    for p in spaths:
        f = p / "scMalignantFinder" / "classifier.py"
        if f.exists():
            spec = importlib.util.spec_from_file_location("scMF_classifier", str(f))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.scMalignantFinder
    raise RuntimeError("Could not locate scMalignantFinder/classifier.py in site-packages")

def main():
    ap = argparse.ArgumentParser(description="Run scMalignantFinder on an .h5ad using pretrained resources")
    ap.add_argument("--h5ad", required=True, help="Input AnnData .h5ad")
    ap.add_argument("--resources_dir", required=True, help="Dir containing model.joblib + ordered_feature.tsv")
    ap.add_argument("--feature_path", required=True, help="Path to combined_tumor_up_down_degs.txt")
    ap.add_argument("--out_h5ad", required=True, help="Output .h5ad with predictions")
    ap.add_argument("--method", default="LogisticRegression", choices=["LogisticRegression", "RandomForest", "XGBoost"])
    ap.add_argument("--norm", action="store_true", help="Normalize test data (default off unless set)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    scMalignantFinder = load_scmf_classifier()

    model = scMalignantFinder(
        test_input=args.h5ad,
        pretrain_dir=args.resources_dir,
        train_h5ad_path=None,
        feature_path=args.feature_path,
        model_method=args.method,
        norm_type=args.norm,
        n_thread=args.threads
    )

    model.load()
    adata = model.predict()
    adata.write_h5ad(args.out_h5ad)

    print("Wrote:", args.out_h5ad)
    print(adata.obs["scMalignantFinder_prediction"].value_counts(dropna=False))
    print(adata.obs["malignancy_probability"].describe())

if __name__ == "__main__":
    main()