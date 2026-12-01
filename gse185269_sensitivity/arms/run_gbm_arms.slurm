#!/bin/bash
#SBATCH --job-name=GBM_arms
#SBATCH --partition=genacc_q
#SBATCH --array=0-9
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/arms_%A_%a.out
#SBATCH --error=/gpfs/research/fangroup/pb25e/malignant/gr_revision1/logs/gse185269/arms_%A_%a.err
#
# GSE185269 three-arm comparison (arm C = 03_cna_only_arm.py, already done).
#   tasks 0-4 : joint DeepMalignant (public code, seeded copy), seeds 42-46
#   tasks 5-9 : expression-only AE, seeds 42-46
# Each task: train -> autocall with the ORIGINAL run's stored arguments -> evaluate vs DNA labels.
# Task 0 must reproduce run_public_var002 byte-for-byte, otherwise it fails.

set -euo pipefail

ROOT=/gpfs/research/fangroup/pb25e/malignant
REV="$ROOT/gr_revision1"
PUB="$REV/external/DeepMalignant_github"
TOOLS="$REV/scripts/sensitivity_gse185269/arms"           # where these helper files live
PYBIN=/gpfs/home/pb25e/.conda/envs/scgclust_rna/bin/python
SEEDED="$REV/revision_trainers/train_seeded_attn.py"       # make_seeded_trainer.py, then make_attn_trainer.py
                                                          # (seeded + read-only attention diagnostic)
EXPRONLY="$REV/train_rna_expronly_seeded.py"
AUTOCALL="$ROOT/auto_call_tumor_clusters_unsup_v2.py"       # CONFIRM: the copy that produced the GBM autocall
GRAPH="$REV/results/gse185269/graphs/GSE185269_RNAfeat_CNAedge_var002_k20_p4.npz"
DMDIR="$REV/results/gse185269/deepmalignant"
ORIG=run_public_var002
TAG=autocall2_centerNone_v1
META="$DMDIR/$ORIG.$TAG.meta.json"
ANN="$REV/data/orthogonal_validation/GSE185269/original_geo/GSE185269_scONEseq_GBM_sample_annotation.csv.gz"
EVALDIR="$REV/results/gse185269/arms/eval"
EXPECTED_COMMIT=c72532aa1b9a3b4ef2566007936931389d6b4bca

TID=${SLURM_ARRAY_TASK_ID}
SEED=$((42 + TID % 5))
if (( TID < 5 )); then ARM=joint; else ARM=expronly; fi
RUN="arm_${ARM}_s${SEED}"
NEW="$DMDIR/$RUN"
mkdir -p "$EVALDIR"

# ---- guards
[[ "$(git -C "$PUB" rev-parse HEAD)" == "$EXPECTED_COMMIT" ]] || { echo "public commit mismatch"; exit 1; }
git -C "$PUB" diff --quiet -- && git -C "$PUB" diff --cached --quiet -- || { echo "public repo modified"; exit 1; }
for f in "$PYBIN" "$SEEDED" "$EXPRONLY" "$AUTOCALL" "$GRAPH" "$META" "$ANN"; do test -e "$f" || { echo "missing $f"; exit 1; }; done

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK}" TF_NUM_INTEROP_THREADS=2 TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES=""

echo "=== $RUN  (task $TID, host $(hostname), $(date)) ==="

COMMON=(--npz "$GRAPH" --hidden1 64 --hidden2 16 --dropout 0.0 --epochs 1000 --lr 0.001
        --clusterer leiden --latent_knn 30 --latent_metric euclidean --latent_weight_mode connectivity
        --resolution 2.0 --zscore_features --seed "$SEED" --out_prefix "$NEW")

if [[ "$ARM" == joint ]]; then
    cd "$PUB"
    PYTHONPATH="$PUB" "$PYBIN" -u "$SEEDED" "${COMMON[@]}" \
        --lambda_contrast 0.25 --n_neg 256 --temperature 0.1
else
    # expression-only AE: no graph, no CNA contrastive loss; explicit dropout/epochs (its defaults are 0.4/500)
    cd "$REV"
    PYTHONPATH="$ROOT" "$PYBIN" -u "$EXPRONLY" "${COMMON[@]}"
fi

# ---- task 0: training outputs must equal the original run byte-for-byte
if (( TID == 0 )); then
    n=0
    for f in "$DMDIR/$ORIG".*; do
        sfx="${f#"$DMDIR/$ORIG"}"
        [[ "$sfx" == .${TAG}* || "$sfx" == *.json || "$sfx" == *.log ]] && continue
        cmp -s "$f" "$NEW$sfx" || { echo "REPRODUCTION FAILED: $sfx differs"; exit 1; }
        echo "identical: $sfx"; n=$((n+1))
    done
    (( n > 0 )) || { echo "no training outputs compared"; exit 1; }
fi

# ---- joint arm: attention diagnostic must reconstruct the trainer latent
if [[ "$ARM" == joint ]]; then
    "$PYBIN" -c "import json,sys; d=json.load(open(sys.argv[1]))['cna_weights']; r=d['recon_max_abs_diff_vs_trainer_latent']/max(d['latent_scale_max_abs'],1e-12); print(f'attention recon rel. error = {r:.2e}'); sys.exit(0 if r < 1e-3 else 1)" "$NEW.attention_stats.json" || { echo "ATTENTION RECONSTRUCTION FAILED"; exit 1; }
fi

# ---- autocall with the original run's exact arguments (paths switched to this run)
ARGS=$("$PYBIN" "$TOOLS/autocall_args_from_meta.py" "$META" "$ORIG" "$RUN")
echo "autocall args: $ARGS"
cd "$ROOT"
eval "\"$PYBIN\" -u \"$AUTOCALL\" $ARGS"

if (( TID == 0 )); then
    for sfx in tumor_clusters.txt per_cell.tsv; do
        cmp -s "$DMDIR/$ORIG.$TAG.$sfx" "$NEW.$TAG.$sfx" || { echo "AUTOCALL REPRODUCTION FAILED: $sfx"; exit 1; }
    done
    echo "autocall reproduced"
fi

# ---- evaluate against DNA labels
"$PYBIN" "$TOOLS/eval_dna.py" --prefix "$NEW.$TAG" --annotation "$ANN" \
    --arm "$ARM" --seed "$SEED" --out_tsv "$EVALDIR/$RUN.tsv"
echo "=== done $(date) ==="
