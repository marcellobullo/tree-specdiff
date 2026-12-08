#!/usr/bin/env bash
# RASS paper, Section 5, Figure 4: mean target-call speedup on CIFAR-10 and FFHQ.
#
#   DEVICES="cuda:0 cuda:1" bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-pixel-space/run.sh
#
# 500 images per configuration, N = 100, eps in {0.1, 0.3, 0.6},
# (K, L) in {(2, 3), (2, 5), (3, 4), (4, 4)}, leaves evaluated (B = |V|), RMC on
# the chain with the same budget, RASS with the inverse-CDF residual (see the
# configs). The devices share the images (--parallel images). A cell whose
# meta.json exists is skipped, so the script continues after an interruption.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
DEVICES="${DEVICES:-cuda:0}"
OUT="${OUT:-results/rass/section-5-pixel-space}"
DATASETS="${DATASETS:-cifar10 ffhq}"
EPS="${EPS:-0.1 0.3 0.6}"
CONFIGS="${CONFIGS:-2,3 2,5 3,4 4,4}"
RULES="${RULES:-d-grs rass rmc}"

cell() {  # output folder, then options of specdiff.generate.edm
  local out=$1; shift
  if [[ -f "$out/meta.json" ]]; then echo "skip $out"; return; fi
  echo "run  $out"
  python -m specdiff.generate.edm --devices $DEVICES --parallel images --out "$out" "$@"
}

for dataset in $DATASETS; do
  # Nodes per target call: a memory limit only. 64x64 images take 4x the memory.
  per_call=$([[ $dataset == cifar10 ]] && echo 500 || echo 100)
  for eps in $EPS; do
    run="$OUT/${dataset}_n500_eps${eps}_budget"
    cell "$run/plain-target" --config "$HERE/config-$dataset.json" --eps "$eps" --rule target
    for kl in $CONFIGS; do
      K=${kl%,*} L=${kl#*,}
      nodes=$(( (K ** (L + 1) - 1) / (K - 1) ))     # |V| of the (K, L) tree
      batch=$(( per_call / nodes > 0 ? per_call / nodes : 1 ))
      for rule in $RULES; do
        cell "$run/K${K}_L${L}/$rule" --config "$HERE/config-$dataset.json" --eps "$eps" \
          --rule "$rule" --branching "$K" --lookahead "$L" --sample-batch "$batch"
      done
    done
  done
done

python -m specdiff.plotting.speedup --root "$OUT" --x nodes --title "" --out "$OUT/figure-4"
