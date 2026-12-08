#!/usr/bin/env bash
# D-GRS rebuttal: SD3.5-medium at its native 1024 x 1024 (shift 3.0 is its own
# setting there, not a 512 px correction). Wall clock of RMC, D-GRS and the
# standard sampler, L = 2, K in {2, ..., 7}, leaves evaluated, nearest prefetch,
# RMC chain matched to the drafted budget K + K^2. One image at a time, each
# target call divided between the devices, paired seeds, shuffled method order.
#
#   DEVICES="cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5 cuda:6 cuda:7" \
#     bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/rebuttal-sd3-1024/run.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
DEVICES="${DEVICES:-cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5 cuda:6 cuda:7}"
AFFINITY="${AFFINITY:-}"
OUT="${OUT:-results/dgrs/rebuttal-sd3-1024}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

methods=()
for K in 2 3 4 5 6 7; do methods+=("d-grs:$K:2:1" "rmc:1:$((K + K * K)):1"); done
mkdir -p "$OUT"
python papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/benchmark_sd3_multi_gpu.py \
  --devices $DEVICES --affinity $AFFINITY --mode full --methods "${methods[@]}" \
  --single-gpu-methods --repeats 1 --warmup 1 \
  --network stabilityai/stable-diffusion-3.5-medium --prompts data/coco30k_val2014.txt \
  --prompt-cache "$OUT/prompt-cache" --num-samples "$NUM_SAMPLES" --num-steps 50 --eps 0.8 \
  --shift 3 --guidance-scale 7 --resolution-px 1024 --dtype bfloat16 --out "$OUT"
python "$HERE/table.py" "$OUT"
