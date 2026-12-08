#!/usr/bin/env bash
# RASS paper, Section 4, Figure 3: per-node acceptance on the projected Gaussian
# pair (analytic, CPU only, about two minutes).
#
#   bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-4-acceptance/run.sh
#
# Top: acceptance against delta for K in {2, 4, 8}. Bottom: acceptance over the
# rank-weight simplex W_3 at delta in {0.25, 0.5, 1, 2}. Both scripts write the
# CSV files that the pgfplots files draw, and a matplotlib preview. If pdflatex
# is installed, the figure is then compiled to figure3.pdf.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
OUT="${OUT:-results/rass/section-4-acceptance}"

python "$HERE/figure3_acceptance.py" --out "$OUT"
python "$HERE/figure3_simplex.py" --out "$OUT"

if command -v pdflatex > /dev/null; then
  (cd "$OUT" && TEXINPUTS="$HERE/pgfplots:" pdflatex -interaction=batchmode figure3.tex > /dev/null \
    && echo "wrote $OUT/figure3.pdf") || echo "pdflatex failed; see $OUT/figure3.log"
fi
