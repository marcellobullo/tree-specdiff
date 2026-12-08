#!/usr/bin/env bash
# RASS paper, Appendix D.6, Tables 7-9: numerical validation of the residual sampler (CPU only).
#
#   WORKERS=16 bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-d6-residual-sampler-validation/run.sh
#
# quantile_accuracy.py takes three of its cases from the gaps logged by the rank
# ablation (Appendix E.7, results/ablation_rank); run that first.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
WORKERS="${WORKERS:-16}"
OUT="${OUT:-results/rass/appendix-d6}"

# D.6.1, Table 7: interval detection of the 513-point crossing search.
python "$HERE/interval_detection.py" --workers "$WORKERS" --ks 2 3 4 5 6 7 --out "$OUT/interval_detection"
python "$HERE/interval_detection.py" --workers "$WORKERS" --ks 8 10 15 --policies optimized \
  --out "$OUT/interval_detection_large_k"
# D.6.2, Table 8: quantile accuracy and the output law of the verifier.
python "$HERE/quantile_accuracy.py" --workers "$WORKERS" --out "$OUT/quantile_accuracy" \
  --ablation-rank results/ablation_rank
# D.6.3, Table 9: the rejection sampler.
python "$HERE/rejection_sampler.py" --workers "$WORKERS" --out "$OUT/rejection_sampler" \
  --quantile-results "$OUT/quantile_accuracy"
