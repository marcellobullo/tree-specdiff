#!/usr/bin/env bash
# D-GRS paper, Section 5.1, Figure 3: the Gaussian-mixture target (CPU only).
#
#   WORKERS=8 bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/section-5-1-gaussian-mixture/run.sh
#
# Five isotropic Gaussians in R^200, T = 30 steps, eps = 1.0, K, L in {1, ..., 7},
# 100 trajectories per (K, L), D-GRS against the RMC chain of length B.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
WORKERS="${WORKERS:-8}"
OUT="${OUT:-results/dgrs/section-5-1-gaussian-mixture}"

python -m specdiff.generate.gaussian_mixture --out "$OUT" \
  --dimension 200 --num-components 5 --num-steps 30 --eps 1.0 \
  --K-values 1 2 3 4 5 6 7 --L-values 1 2 3 4 5 6 7 --rules d-grs rmc \
  --replicates 100 --match budget --prefetch nearest --lazy --n-workers "$WORKERS"
python -m specdiff.plotting.gaussian_mixture --out "$OUT"
