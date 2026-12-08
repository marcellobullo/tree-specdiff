#!/usr/bin/env bash
# RASS paper, Appendix E.4, Figure 16 and Tables 11-17: wall-clock time and peak memory.
#
#   PARTS="cifar10 ffhq" DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" \
#     AFFINITY="cuda:0=0-5 cuda:1=6-11 cuda:2=12-17 cuda:3=18-23" \
#     bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e4-wall-clock/run.sh
#
# One image at a time; every target call of a speculative method is divided
# between all DEVICES (specdiff.parallel.SplitVelocity), and every method also
# runs on DEVICES[0] alone. The standard sampler runs on DEVICES[0] in the same
# job, with paired seeds and a shuffled method order. Timing covers the initial
# noise, sampling, decoding and the copy of the pixels to the CPU; model loading
# is excluded. RASS uses the rejection residual (the library default) and the
# precomputed rank weights (../appendix-d1-rank-weights/precompute.py).
#
# The paper: CIFAR-10, FFHQ, PixelDiT-XL and FLUX.2 on four RTX A6000 GPUs of one
# CPU socket, each process pinned to six cores of that socket (AFFINITY);
# SD3.5-medium on eight GPUs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
DEVICES="${DEVICES:-cuda:0 cuda:1 cuda:2 cuda:3}"
AFFINITY="${AFFINITY:-}"
OUT="${OUT:-results/rass/appendix-e4-wall-clock}"
PARTS="${PARTS:-cifar10 ffhq sd3 pixeldit flux2}"
RANK_WEIGHTS="${RANK_WEIGHTS:-results/rank_weights.npz}"
PIXELDIT_CKPT="${PIXELDIT_CKPT:-}"                     # PixelDiT-XL ImageNet-256 checkpoint
FLUX2_DIR="${FLUX2_DIR:-${SPECDIFF_FLUX2_DIR:-}}"     # local FLUX.2 [klein] base 9B
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
COMMON=(--devices $DEVICES --affinity $AFFINITY --rank-weights "$RANK_WEIGHTS")

done_already() { [[ -f "$1/runtime.json" ]] && grep -q '"summary"' "$1/runtime.json"; }

# Four methods at drafted budget B = (|V| - 1): "tree B" -> rmc, d-grs, rass, block@parent.
methods() {
  local spec
  for spec in "$@"; do
    set -- $spec
    echo "rmc:1:$2:1 d-grs:$1:1 rass:$1:1 block:1:$2:1@parent"
  done
}

edm() {  # dataset network eps methods...
  local dataset=$1 network=$2 eps=$3; shift 3
  local out="$OUT/${dataset}_e$eps"
  done_already "$out" && { echo "skip $out"; return; }
  mkdir -p "$out"
  python "$HERE/benchmark_edm_multi_gpu.py" "${COMMON[@]}" --mode full \
    --methods "$@" --single-gpu-methods --network "edm/$network" --num-steps 100 \
    --eps "$eps" --labels auto --num-samples 100 --repeats 1 --warmup 2 --seed 0 \
    --order-seed 0 --prefetch nearest --out "$out" 2>&1 | tee "$out/benchmark.log"
}

# Tables 12 and 13: CIFAR-10 and FFHQ, eps in {0.1, 0.3, 0.6}. A tree is either
# "K:L" or the widths of its levels, "2-2-2-2-3".
if [[ " $PARTS " == *" cifar10 "* ]]; then
  for eps in 0.3 0.1 0.6; do
    edm cifar edm-cifar10-32x32-cond-vp.pkl "$eps" $(methods "2:3 14" "2:4 30" "2:5 62" \
      "2-2-2-2-3 78" "2-2-2-2-4 94" "2-2-2-3-3 110" "3:4 120")
  done
fi
if [[ " $PARTS " == *" ffhq "* ]]; then
  for eps in 0.3 0.1 0.6; do
    edm ffhq edm-ffhq-64x64-uncond-vp.pkl "$eps" $(methods "2-2-1 10" "2:3 14" "2:4 30" "2:5 62" "3:4 120")
  done
fi

# Table 14: SD3.5-medium at 512 x 512 (and 1024 x 1024), N = 50, eps 0.8, guidance 7, shift 3.
sd3_methods() {  # L K...
  local L=$1 K B; shift
  for K in "$@"; do
    B=$((K + K * K)); [[ $L == 3 ]] && B=$((B + K * K * K))
    echo "rmc:1:$B:1 d-grs:$K:$L:1 rass:$K:$L:1 block:1:$B:1@parent"
  done
}
if [[ " $PARTS " == *" sd3 "* ]]; then
  for px in 512 1024; do
    out="$OUT/sd3_$px"
    done_already "$out" && { echo "skip $out"; continue; }
    if [[ $px == 512 ]]; then m="$(sd3_methods 2 2 3 4 5 6) $(sd3_methods 3 2 3 4 5 6)"
    else m="$(sd3_methods 2 2 3 4 5 6) $(sd3_methods 3 2 3)"; fi
    mkdir -p "$out"
    python "$HERE/benchmark_sd3_multi_gpu.py" "${COMMON[@]}" --mode full --methods $m \
      --single-gpu-methods --repeats 1 --warmup 1 \
      --network stabilityai/stable-diffusion-3.5-medium --prompts data/coco30k_val2014.txt \
      --prompt-cache "$OUT/prompt-cache_$px" --num-samples 100 --num-steps 50 --eps 0.8 \
      --shift 3 --guidance-scale 7 --resolution-px "$px" --dtype bfloat16 --out "$out"
  done
fi

# Table 15 and Figure 5 (left, middle): PixelDiT-XL, ImageNet 256, N = 100, eps 0.8,
# guidance 3.25 on t in (0.1, 1), K in {2, ..., 6}, L in {2, 3}.
if [[ " $PARTS " == *" pixeldit "* && -n $PIXELDIT_CKPT ]]; then
  python "$HERE/benchmark_pixeldit_multi_gpu.py" --devices $DEVICES --affinity $AFFINITY \
    --rank-weights "$RANK_WEIGHTS" --ckpt "$PIXELDIT_CKPT" --stages probe L2 L3 \
    --images 0:100 --eps 0.8 --num-steps 100 --guidance 3.25 --out "$OUT/pixeldit"
fi

# Table 16 and Figure 5 (right): FLUX.2 [klein] base 9B, 512 x 512, N = 50, eps 0.8, guidance 4.
if [[ " $PARTS " == *" flux2 "* && -n $FLUX2_DIR ]]; then
  python "$HERE/benchmark_flux2_multi_gpu.py" --devices $DEVICES --affinity $AFFINITY \
    --rank-weights "$RANK_WEIGHTS" --model-dir "$FLUX2_DIR" --stages check probe L2 \
    --images 0:100 --eps 0.8 --num-steps 50 --guidance 4.0 --resolution 512 \
    --prompt-cache "$OUT/flux2-prompt-cache" --out "$OUT/flux2"
fi
