#!/usr/bin/env bash
# RASS paper, Section 5, Figure 6: target-call speedup of SD3.5-medium (NFE only).
#
#   DEVICES="cuda:0 cuda:1 cuda:2 cuda:3" bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/section-5-latent-space/run.sh
#
# 100 COCO 2014 captions with paired noise, N = 50, guidance 7, shift 3, eps 0.8,
# K in {2, ..., 6}, L in {2, 3}, leaves evaluated (B = |V|), RMC on the chain with
# the same budget, RASS with the inverse-CDF residual (config-sd3.json). One
# image at a time; each target call is divided between the devices
# (--parallel split). The paper took these target calls from the wall-clock
# runs of Appendix E.4, which use the same protocol.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
DEVICES="${DEVICES:-cuda:0}"
OUT="${OUT:-results/rass/section-5-latent-space}"
RULES="${RULES:-d-grs rass rmc}"
PARALLEL=$([[ $DEVICES == *" "* ]] && echo split || echo none)
run="$OUT/sd3_n100_eps0.8_budget"

cell() {  # output folder, then options of specdiff.generate.sd3
  local out=$1; shift
  if [[ -f "$out/meta.json" ]]; then echo "skip $out"; return; fi
  echo "run  $out"
  python -m specdiff.generate.sd3 --config "$HERE/config-sd3.json" --devices $DEVICES \
    --parallel "$PARALLEL" --prompt-cache "$OUT/prompt-cache" --out "$out" "$@"
}

cell "$run/plain-target" --rule target
for L in 2 3; do
  for K in 2 3 4 5 6; do
    for rule in $RULES; do
      cell "$run/K${K}_L${L}/$rule" --rule "$rule" --branching "$K" --lookahead "$L"
    done
  done
done

python -m specdiff.plotting.speedup --root "$OUT" --x nodes --title "" --out "$OUT/figure-6-budget"
python -m specdiff.plotting.speedup --root "$OUT" --x k --title "" --out "$OUT/figure-6-branching"
