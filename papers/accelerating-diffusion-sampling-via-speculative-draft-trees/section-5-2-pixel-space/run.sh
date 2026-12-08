#!/usr/bin/env bash
# D-GRS paper, Section 5.2: Figure 4 (NFE speedup on CIFAR-10 and FFHQ) and the FID check.
#
#   DEVICES="cuda:0 cuda:1" bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/section-5-2-pixel-space/run.sh
#   FID=1 FFHQ_DATA=/path/ffhq-images DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" bash .../run.sh
#
# 100 images per configuration, N = 100, eps in {0.1, 0.3, 0.6},
# (K, L) in {(2, 3), (2, 5), (3, 4), (4, 4)}, i.e. B in {14, 62, 120, 340};
# RMC on the chain (1, B). With FID=1: 50,000 images with K = 2, L = 3, eps 0.3.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
DEVICES="${DEVICES:-cuda:0}"
OUT="${OUT:-results/dgrs/section-5-2-pixel-space}"
FID="${FID:-0}"
FFHQ_DATA="${FFHQ_DATA:-}"

cell() {  # output folder, then options of specdiff.generate.edm
  local out=$1; shift
  if [[ -f "$out/meta.json" ]]; then echo "skip $out"; return; fi
  echo "run  $out"
  python -m specdiff.generate.edm --devices $DEVICES --parallel images --out "$out" "$@"
}

for dataset in cifar10 ffhq; do
  per_call=$([[ $dataset == cifar10 ]] && echo 500 || echo 100)   # nodes per target call (memory)
  if [[ $FID == 1 ]]; then
    run="$OUT/fid/${dataset}_n50000_eps0.3_budget"
    cell "$run/plain-target" --config "$HERE/config-$dataset.json" --eps 0.3 \
      --num-samples 50000 --rule target --sample-batch "$per_call"
    for rule in d-grs rmc; do
      cell "$run/K2_L3/$rule" --config "$HERE/config-$dataset.json" --eps 0.3 \
        --num-samples 50000 --rule "$rule" --branching 2 --lookahead 3 --sample-batch $((per_call / 7))
    done
    data=()
    if [[ $dataset == ffhq ]]; then
      [[ -n $FFHQ_DATA ]] || { echo "set FFHQ_DATA to score FFHQ"; continue; }
      data=(--data "$FFHQ_DATA")
    fi
    python -m specdiff.metrics.fid --dataset "$dataset" "${data[@]}" --device "${DEVICES%% *}" \
      --samples "$run/plain-target" "$run"/K2_L3/* --output "$run/fid.json"
    continue
  fi
  for eps in 0.1 0.3 0.6; do
    run="$OUT/${dataset}_n100_eps${eps}_budget"
    cell "$run/plain-target" --config "$HERE/config-$dataset.json" --eps "$eps" --rule target
    for kl in 2,3 2,5 3,4 4,4; do
      K=${kl%,*} L=${kl#*,}
      internal=$(( (K ** L - 1) / (K - 1) ))      # |I| of the (K, L) tree
      batch=$(( per_call / internal > 0 ? per_call / internal : 1 ))
      for rule in d-grs rmc; do
        cell "$run/K${K}_L${L}/$rule" --config "$HERE/config-$dataset.json" --eps "$eps" \
          --rule "$rule" --branching "$K" --lookahead "$L" --sample-batch "$batch"
      done
    done
  done
done

[[ $FID == 1 ]] || python -m specdiff.plotting.speedup --root "$OUT" --x budget --title "" --out "$OUT/figure-4"
