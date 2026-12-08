#!/usr/bin/env bash
# RASS paper, Appendix D.4, Tables 4-6: the time of each phase of a round, within
# complete generation, on four GPUs (each target call divided between them).
#
#   DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" AFFINITY="cuda:0=0-5 cuda:1=6-11 cuda:2=12-17 cuda:3=18-23" \
#     PIXELDIT_CKPT=/path/pixeldit_xl_in256.pt \
#     bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d3-d4-overhead/run.sh
#
# CIFAR-10: N = 100, eps 0.3, (K, L) in {(2, 5), (4, 4)}, 50 images.
# PixelDiT-XL: N = 100, eps 0.8, guidance 3.25, (K, L) in {(2,2), (3,2), (4,2), (2,3), (3,3)}, 50 images.
# Precompute the rank weights first (../appendix-d1-rank-weights/precompute.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
DEVICES="${DEVICES:-cuda:0 cuda:1 cuda:2 cuda:3}"
AFFINITY="${AFFINITY:-}"                              # CPU cores per device, optional
OUT="${OUT:-results/rass/appendix-d3-d4-overhead}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

python "$HERE/breakdown_edm.py" --devices $DEVICES --affinity $AFFINITY --configs 2:5 4:4 \
  --network edm/edm-cifar10-32x32-cond-vp.pkl --num-steps 100 --eps 0.3 --labels auto \
  --num-samples 50 --out "$OUT/breakdown_cifar_e0.3"

if [[ -n "${PIXELDIT_CKPT:-}" ]]; then
  python "$HERE/../appendix-e4-wall-clock/benchmark_pixeldit_multi_gpu.py" \
    --devices $DEVICES --affinity $AFFINITY --ckpt "$PIXELDIT_CKPT" \
    --stages breakdown --eps 0.8 --num-steps 100 --guidance 3.25 \
    --breakdown-configs 2:2 3:2 4:2 2:3 3:3 --breakdown-images 50 --out "$OUT"
fi

python "$HERE/table.py" --out "$OUT/tables"
