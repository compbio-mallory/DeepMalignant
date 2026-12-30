#!/usr/bin/env python3
"""
1) Reconstruct each sample's base feature-gene list and check it matches the
   column count of the inputs.npz the v2 runs trained on.
2) Self-check: column-drop reproduces an old rebuilt perturbed input exactly.
3) Write the run manifest: 33 samples x 9 pathways (observed)
   + 4 samples x 9 pathways x N_NULL random same-size removals (null).
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_pert_input_v2 import read_lines, base_gene_list, build, kept_master

PATHWAYS = [  # (name, file in signatures/, k for the null = old GENE_COUNTS)
    ("normal_enriched", "normal_enriched.txt", 15),
    ("Invasion", "Invasion.txt", 97),
    ("DNA_damage", "DNA_damage.txt", 110),
    ("DNA_repair", "DNA_repair.txt", 119),
    ("Cell_Cycle", "Cell_Cycle.txt", 137),
    ("enabling_replicative_immortality", "enabling_replicative_immortality.txt", 275),
    ("resisting_cell_death", "resisting_cell_death", 436),
    ("evading_growth_supressors", "evading_growth_supressors.txt", 926),
    ("genome_instability_and_mutation", "genome_instability_and_mutation.txt", 1105),
]
NULL_SAMPLES = [("moncada2020", "PDAC_A"), ("moncada2020", "PDAC_B"),
                ("gao2021", "DCIS1"), ("lee2020", "SMC01")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2_manifest", required=True)
    ap.add_argument("--genes_map", required=True, help="TSV: dataset<TAB>Genes.txt")
    ap.add_argument("--master_sig", required=True)
    ap.add_argument("--sig_dir", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--n_null", type=int, default=50)
    ap.add_argument("--null_seed0", type=int, default=5000)
    ap.add_argument("--check_old_npz", default=None)
    ap.add_argument("--check_dataset", default="moncada2020")
    ap.add_argument("--check_sample", default="PDAC_A")
    ap.add_argument("--check_pathway_file", default=None)
    a = ap.parse_args()

    master = read_lines(a.master_sig)
    gmap = dict(l.split("\t")[:2] for l in read_lines(a.genes_map))
    rows = [l.split("\t") for l in read_lines(a.v2_manifest)[1:]]
    for _, f, k in PATHWAYS:
        p = os.path.join(a.sig_dir, f)
        if not os.path.exists(p):
            sys.exit(f"[FATAL] missing pathway file {p}")
        n_in = len(kept_master(master, pathway_file=p)[1])
        print(f"[PATHWAY] {f:42s} genes in master={n_in:5d}  null k={k}")

    ok = True
    samples = {}
    for ds, sid, npz, cells, cna in rows:
        if ds not in gmap:
            sys.exit(f"[FATAL] no Genes.txt for {ds} in {a.genes_map}")
        bg = base_gene_list(gmap[ds], master)
        ncol = np.load(npz, allow_pickle=True)["rna_feat"].shape[1]
        good = ncol == len(bg)
        ok &= good
        gdir = os.path.join(a.out_root, "base_genes", ds)
        os.makedirs(gdir, exist_ok=True)
        gpath = os.path.join(gdir, f"{sid}.txt")
        with open(gpath, "w") as f:
            f.write("\n".join(bg) + "\n")
        samples[(ds, sid)] = (npz, gpath, cells, cna)
        print(f"[GENES] {ds:13s} {sid:12s} npz cols={ncol:5d} reconstructed={len(bg):5d} "
              f"{'OK' if good else 'MISMATCH'}")
    if not ok:
        sys.exit("[FATAL] gene-list reconstruction mismatch; nothing written")

    if a.check_old_npz:
        npz, gpath, _, _ = samples[(a.check_dataset, a.check_sample)]
        d, meta = build(npz, read_lines(gpath), master, pathway_file=a.check_pathway_file)
        old = np.load(a.check_old_npz, allow_pickle=True)
        same = (d["rna_feat"].shape == old["rna_feat"].shape
                and np.array_equal(d["rna_feat"], old["rna_feat"])
                and np.array_equal(d["edge_index"], old["edge_index"])
                and np.allclose(d["edge_weight"], old["edge_weight"], rtol=0, atol=1e-6))
        print(f"[CHECK] edge_weight max |diff| = {float(np.abs(d['edge_weight'] - old['edge_weight']).max()):.2e}")
        print(f"[CHECK] column-drop vs old rebuilt input: shape {d['rna_feat'].shape} vs "
              f"{old['rna_feat'].shape} -> {'IDENTICAL' if same else 'DIFFERENT'}")
        if not same:
            sys.exit("[FATAL] self-check failed; nothing written")

    out = []
    for (ds, sid), (npz, gpath, cells, cna) in samples.items():
        minref = 800 if ds == "qian2020" else 500
        for name, f, k in PATHWAYS:
            od = os.path.join(a.out_root, "observed", ds, sid, name)
            out.append(["pathway", ds, sid, name, "NA", "NA", str(k), os.path.join(a.sig_dir, f),
                        npz, gpath, cells, cna, str(minref), od])
    for ds, sid in NULL_SAMPLES:
        npz, gpath, cells, cna = samples[(ds, sid)]
        minref = 800 if ds == "qian2020" else 500
        for name, f, k in PATHWAYS:
            for r in range(a.n_null):
                od = os.path.join(a.out_root, "null", ds, sid, name, f"rand_{r:03d}")
                out.append(["null", ds, sid, name, str(r), str(a.null_seed0 + r), str(k), "NA",
                            npz, gpath, cells, cna, str(minref), od])
    man = os.path.join(a.out_root, "run_manifest.tsv")
    with open(man, "w") as f:
        f.write("kind\tdataset\tsample\tpathway\tdraw\tgene_seed\tk\tpathway_file\t"
                "base_npz\tbase_genes\tcells_csv\tcna_csv\tminref\toutdir\n")
        for r in out:
            f.write("\t".join(r) + "\n")
    n_obs = sum(r[0] == "pathway" for r in out)
    print(f"[OK] wrote {man}: {len(out)} runs ({n_obs} observed, {len(out) - n_obs} null)")
    print(f"[OK] chunk size for --array=0-99: {(len(out) + 99) // 100} runs per task")


if __name__ == "__main__":
    main()
