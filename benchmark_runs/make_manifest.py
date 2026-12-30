"""Find per-sample inputs for the benchmark samples, verify them, write the v2 manifest,
and print the settings recorded in each dataset's old runs."""
import glob, json, os
import numpy as np

ROOT = "/gpfs/research/fangroup/pb25e/malignant"
OLD = f"{ROOT}/results/autocall2_locked_v1"
DATASETS = {
    "gao2021": "datasets/gao_et_al_2021/splits_gao2021",
    "qian2020": "datasets/qian_et_al_2020/splits_qian2020",
    "lee2020": "datasets/lee_et_al_2020/splits_lee2020",
    "moncada2020": "datasets/moncada_et_al_2020/splits_moncada2020",
    "olalekan2021": "datasets/olalekan_2021/splits_olalekan2021",
}
os.chdir(ROOT)
rows, problems = [], []
for ds, split in DATASETS.items():
    sids = sorted(os.path.basename(p)[len("Cells.sample_"):-len(".csv")]
                  for p in glob.glob(f"{split}/cells_csv/Cells.sample_*.csv")
                  if not p.endswith(".cna.csv"))
    for sid in sids:
        cands = [f"{OLD}/{ds}/inputs/{sid}.npz",
                 *glob.glob(f"{OLD}/{ds}/inputs/*_sample_{sid}.npz"),
                 f"{OLD}/{ds}/per_sample/sample_{sid}/inputs.npz",
                 f"{OLD}/{ds}/per_sample/{sid}/inputs.npz",
                 f"{OLD}/{ds}/per_sample/{sid}/run.npz"]
        npz = next((c for c in cands if os.path.isfile(c)), None)
        cells = f"{split}/cells_csv/Cells.sample_{sid}.csv"
        cna = f"{split}/cna/CNA.sample_{sid}.csv"
        missing = [n for n, p in (("npz", npz), ("cells", cells), ("cna", cna)) if not p or not os.path.isfile(p)]
        if not missing:
            keys = set(np.load(npz, allow_pickle=True).files)
            need = {"rna_feat", "edge_index", "edge_weight"}
            if not need <= keys:
                missing.append(f"npz lacks {sorted(need - keys)}")
        if missing:
            problems.append(f"{ds}\t{sid}\t{'; '.join(missing)}")
        else:
            rows.append((ds, sid, os.path.relpath(npz, ROOT), cells, cna))

out = "gr_revision1/scripts/v2_all/manifest.tsv"
with open(out, "w") as f:
    f.write("dataset\tsample\tnpz\tcells_csv\tcna_csv\n")
    for r in rows:
        f.write("\t".join(r) + "\n")
print(f"wrote {out}: {len(rows)} samples")
for ds in DATASETS:
    print(f"  {ds}: {sum(r[0] == ds for r in rows)}  " + " ".join(r[1] for r in rows if r[0] == ds))
print("PROBLEMS:" if problems else "no missing files")
for p in problems:
    print("  " + p)

def show(path):
    with open(path) as f:
        meta = json.load(f)
    args = meta.get("args", meta)
    keep = {k: v for k, v in args.items() if not any(s in k for s in ("path", "csv", "txt", "tsv", "npz", "prefix", "out"))}
    print(f"  {os.path.relpath(path, ROOT)}\n    {json.dumps(keep, sort_keys=True)}")

print("\n=== qian2020 old runs ===")
q = sorted(glob.glob(f"{OLD}/qian2020/runs/**/*.meta.json", recursive=True))
print(f"  {len(q)} meta files under {OLD}/qian2020/runs")
for p in q[:4]:
    show(p)
summ = sorted(glob.glob(f"{OLD}/qian2020/runs/**/*summary.txt", recursive=True))
print(f"  {len(summ)} summary files, e.g. " + ", ".join(os.path.relpath(s, OLD) for s in summ[:3]))
