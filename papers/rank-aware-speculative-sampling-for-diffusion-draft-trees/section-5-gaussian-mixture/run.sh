#!/usr/bin/env bash
# RASS paper, Section 5, Figure 1: the Gaussian-mixture target (CPU only).
#
#   WORKERS=8 bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-gaussian-mixture/run.sh
#
# Five isotropic Gaussians in R^512, N = 30 steps, eps = 0.3, K, L in {2, ..., 7},
# 100 trajectories per configuration, leaves evaluated (B = |V|), RMC on the
# chain with the same budget, RASS with the inverse-CDF residual. --lazy realizes
# only the committed branch of each tree, which gives the same target calls as
# the full tree (see specdiff.generate.lazy) and makes the large trees feasible.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
WORKERS="${WORKERS:-8}"
OUT="${OUT:-results/rass/section-5-gaussian-mixture}"

# Left panel: speedup against the parallel budget, every (K, L).
python -m specdiff.generate.gaussian_mixture --out "$OUT/sweep" \
  --dimension 512 --num-components 5 --num-steps 30 --eps 0.3 \
  --K-values 2 3 4 5 6 7 --L-values 2 3 4 5 6 7 --rules d-grs rass rmc \
  --replicates 100 --match budget --evaluate-leaves --prefetch nearest \
  --verifier-options '{"rass": {"residual_method": "inverse_cdf"}}' \
  --lazy --n-workers "$WORKERS"
python -m specdiff.plotting.gaussian_mixture --out "$OUT/sweep"

# Right panel: the terminal samples of one tree, on the target density.
python -m specdiff.generate.gaussian_mixture --out "$OUT/samples" \
  --dimension 512 --num-components 5 --num-steps 30 --eps 0.3 \
  --K-values 4 --L-values 4 --rules d-grs rass rmc \
  --replicates 2000 --match budget --evaluate-leaves --prefetch nearest \
  --verifier-options '{"rass": {"residual_method": "inverse_cdf"}}' \
  --lazy --n-workers "$WORKERS" --save-samples
python "$HERE/plot_samples.py" --run "$OUT/samples"
