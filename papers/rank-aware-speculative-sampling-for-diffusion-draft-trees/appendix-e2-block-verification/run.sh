#!/usr/bin/env bash
# RASS paper, Appendix E.2, Table 10: block verification (Soen et al., 2026) under
# three prefetch policies, and RMC and D-GRS under the parent-only policy.
#
#   DEVICES="cuda:0 cuda:1" bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e2-block-verification/run.sh
#
# CIFAR-10 and FFHQ, N = 100, eps 0.3, (K, L) in {(2,3), (2,5), (3,4), (4,4)},
# leaves evaluated, chains with the same budget B = |V|. The paper used 500 images
# for block verification on CIFAR-10 and 100 images for all other entries
# (N_IMAGES). The nearest-policy columns of RMC, D-GRS and RASS come from the
# Section 5 runs (../section-5-pixel-space/run.sh); table.py reads both.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
DEVICES="${DEVICES:-cuda:0}"
OUT="${OUT:-results/rass/appendix-e2-block-verification}"
DATASETS="${DATASETS:-cifar10 ffhq}"
EPS="${EPS:-0.3}"
N_IMAGES="${N_IMAGES:-100}"
CONFIGS="${CONFIGS:-2,3 2,5 3,4 4,4}"

cell() {  # output folder, then options of specdiff.generate.edm
  local out=$1; shift
  if [[ -f "$out/meta.json" ]]; then echo "skip $out"; return; fi
  echo "run  $out"
  python -m specdiff.generate.edm --devices $DEVICES --parallel images --out "$out" "$@"
}

for dataset in $DATASETS; do
  case $dataset in
    cifar10) network=edm/edm-cifar10-32x32-cond-vp.pkl; per_call=500 ;;
    ffhq)    network=edm/edm-ffhq-64x64-uncond-vp.pkl;  per_call=100 ;;
  esac
  for eps in $EPS; do
    for prefetch in nearest none parent; do
      run="$OUT/${dataset}_n${N_IMAGES}_eps${eps}_budget_block"
      [[ $prefetch == nearest ]] || run="${run}-$prefetch"
      rules="block"
      [[ $prefetch == parent ]] && rules="block rmc d-grs"
      for kl in $CONFIGS; do
        K=${kl%,*} L=${kl#*,}
        nodes=$(( (K ** (L + 1) - 1) / (K - 1) ))
        batch=$(( per_call / nodes > 0 ? per_call / nodes : 1 ))
        for rule in $rules; do
          cell "$run/K${K}_L${L}/$rule" --network "$network" --num-steps 100 --eps "$eps" \
            --labels auto --num-samples "$N_IMAGES" --match budget --rule "$rule" \
            --branching "$K" --lookahead "$L" --sample-batch "$batch" \
            --sampler-config "{\"prefetch\": \"$prefetch\", \"evaluate_leaves\": true}"
        done
      done
    done
  done
done

python "$HERE/table.py" --datasets $DATASETS --eps $EPS --n "$N_IMAGES" --root "$OUT"
