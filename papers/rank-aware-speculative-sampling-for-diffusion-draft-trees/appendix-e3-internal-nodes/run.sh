#!/usr/bin/env bash
# RASS paper, Appendix E.3, Figures 8-15: evaluation of the internal nodes only
# (B = |I|), against the full tree (B = |V|) of Section 5.
#
#   DEVICES="cuda:0 cuda:1" WORKERS=8 bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e3-internal-nodes/run.sh
#   PARTS=gm bash .../run.sh            # only the Gaussian mixture (CPU)
#
# All settings are those of Section 5, except that the leaves are not evaluated
# and RMC runs the chain with the same internal-node budget (match:
# verification). The Gaussian mixture is also run with the full tree at the
# churn values that Section 5 does not show (Figures 10 and 11).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
DEVICES="${DEVICES:-cuda:0}"
WORKERS="${WORKERS:-8}"
OUT="${OUT:-results/rass/appendix-e3-internal-nodes}"
PARTS="${PARTS:-gm edm sd3}"
RASS_OPTIONS='{"rass": {"residual_method": "inverse_cdf"}}'

cell() {  # script, output folder, parallel mode, then options of the generation script
  local script=$1 out=$2 parallel=$3; shift 3
  if [[ -f "$out/meta.json" ]]; then echo "skip $out"; return; fi
  echo "run  $out"
  python -m "specdiff.generate.$script" --devices $DEVICES --parallel "$parallel" --out "$out" "$@"
}

# ---- Figures 8-11: Gaussian mixture (CPU)
if [[ " $PARTS " == *" gm "* ]]; then
  for eps in 0.06 0.1 0.3 0.6; do
    for budget in internal full; do
      if [[ $budget == internal ]]; then extra=(--match verification --no-evaluate-leaves)
      else extra=(--match budget --evaluate-leaves); fi
      python -m specdiff.generate.gaussian_mixture --out "$OUT/gm/${budget}_eps$eps" \
        --dimension 512 --num-components 5 --num-steps 30 --eps "$eps" \
        --K-values 1 2 3 4 5 6 7 --L-values 2 3 4 5 6 7 --rules d-grs rass rmc \
        --replicates 100 --prefetch nearest "${extra[@]}" \
        --verifier-options "$RASS_OPTIONS" --lazy --n-workers "$WORKERS"
      python -m specdiff.plotting.gaussian_mixture --out "$OUT/gm/${budget}_eps$eps"
    done
  done
fi

# ---- Figures 12-13: CIFAR-10 and FFHQ, 500 images
if [[ " $PARTS " == *" edm "* ]]; then
  for dataset in cifar10 ffhq; do
    per_call=$([[ $dataset == cifar10 ]] && echo 500 || echo 100)
    for eps in 0.1 0.3 0.6; do
      run="$OUT/edm/${dataset}_n500_eps${eps}_verification"
      cell edm "$run/plain-target" images --config "$HERE/config-$dataset.json" --eps "$eps" --rule target
      for kl in 2,3 2,5 3,4 4,4; do
        K=${kl%,*} L=${kl#*,}
        internal=$(( (K ** L - 1) / (K - 1) ))    # |I| of the (K, L) tree
        batch=$(( per_call / internal > 0 ? per_call / internal : 1 ))
        for rule in d-grs rass rmc; do
          cell edm "$run/K${K}_L${L}/$rule" images --config "$HERE/config-$dataset.json" \
            --eps "$eps" --rule "$rule" --branching "$K" --lookahead "$L" --sample-batch "$batch"
        done
      done
    done
  done
  python -m specdiff.plotting.speedup --root "$OUT/edm" --x verification --title "" --out "$OUT/figure-12"
fi

# ---- Figures 14-15: SD3.5-medium, 100 captions
if [[ " $PARTS " == *" sd3 "* ]]; then
  parallel=$([[ $DEVICES == *" "* ]] && echo split || echo none)
  run="$OUT/sd3/sd3_n100_eps0.8_verification"
  cell sd3 "$run/plain-target" "$parallel" --config "$HERE/config-sd3.json" --rule target \
    --prompt-cache "$OUT/sd3/prompt-cache"
  for L in 2 3; do
    for K in 2 3 4 5 6; do
      for rule in d-grs rass rmc; do
        cell sd3 "$run/K${K}_L${L}/$rule" "$parallel" --config "$HERE/config-sd3.json" \
          --rule "$rule" --branching "$K" --lookahead "$L" --prompt-cache "$OUT/sd3/prompt-cache"
      done
    done
  done
  python -m specdiff.plotting.speedup --root "$OUT/sd3" --x verification --title "" --out "$OUT/figure-14-budget"
  python -m specdiff.plotting.speedup --root "$OUT/sd3" --x k --title "" --out "$OUT/figure-14-branching"
fi
