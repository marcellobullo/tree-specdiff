#!/usr/bin/env bash
# RASS paper, Section 5, Table 1: sample quality (FID and CLIP score).
#
#   DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" FFHQ_DATA=/path/ffhq-images \
#     bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-sample-quality/run.sh
#
# FID: 50,000 images per sampler on CIFAR-10 and FFHQ, (K, L) = (2, 3), eps 0.3.
# CLIP: 100 COCO captions on SD3.5-medium, L = 2, K in {2, ..., 6}, eps 0.8.
# The devices share the images (--parallel images). FFHQ_DATA is a folder or a
# zip of the real FFHQ images at 64 x 64 (CIFAR-10 is downloaded).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
DEVICES="${DEVICES:-cuda:0}"
OUT="${OUT:-results/rass/section-5-sample-quality}"
FFHQ_DATA="${FFHQ_DATA:-}"
SCORE_DEVICE="${SCORE_DEVICE:-${DEVICES%% *}}"

cell() {  # script, output folder, then options of the generation script
  local script=$1 out=$2; shift 2
  if [[ -f "$out/meta.json" ]]; then echo "skip $out"; return; fi
  echo "run  $out"
  python -m "specdiff.generate.$script" --devices $DEVICES --parallel images --out "$out" "$@"
}

# ---- FID: CIFAR-10 and FFHQ
for dataset in cifar10 ffhq; do
  run="$OUT/${dataset}_n50000_eps0.3_budget"
  per_call=$([[ $dataset == cifar10 ]] && echo 500 || echo 100)   # memory limit only
  batch=$(( per_call / 15 ))                                      # |V| = 15 for (2, 3)
  cell edm "$run/plain-target" --config "$HERE/config-$dataset.json" --eps 0.3 \
    --rule target --sample-batch "$per_call"
  for rule in rmc d-grs rass; do
    cell edm "$run/K2_L3/$rule" --config "$HERE/config-$dataset.json" --eps 0.3 \
      --rule "$rule" --branching 2 --lookahead 3 --sample-batch "$batch"
  done
  data=()
  if [[ $dataset == ffhq ]]; then
    [[ -n $FFHQ_DATA ]] || { echo "set FFHQ_DATA to score FFHQ"; continue; }
    data=(--data "$FFHQ_DATA")
  fi
  python -m specdiff.metrics.fid --dataset "$dataset" "${data[@]}" --device "$SCORE_DEVICE" \
    --samples "$run/plain-target" "$run"/K2_L3/* --output "$run/fid.json"
done

# ---- CLIP: SD3.5-medium
run="$OUT/sd3_n100_eps0.8_budget"
cell sd3 "$run/plain-target" --config "$HERE/config-sd3.json" --rule target
for K in 2 3 4 5 6; do
  for rule in rmc d-grs rass; do
    cell sd3 "$run/K${K}_L2/$rule" --config "$HERE/config-sd3.json" \
      --rule "$rule" --branching "$K" --lookahead 2
  done
done
python -m specdiff.metrics.clip --device "$SCORE_DEVICE" --prompts data/coco30k_val2014.txt \
  --baseline "$run/plain-target" --samples "$run/plain-target" "$run"/K*_L2/* \
  --output "$run/clip.json"
