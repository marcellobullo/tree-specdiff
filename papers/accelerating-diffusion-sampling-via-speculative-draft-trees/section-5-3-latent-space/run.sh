#!/usr/bin/env bash
# D-GRS paper, Section 5.3: Figure 5 (NFE speedup of SD3.5 against K) and Table 1 (CLIP score).
#
#   DEVICES="cuda:0 cuda:1" bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/section-5-3-latent-space/run.sh
#
# 100 COCO 2014 captions, 512 x 512, T = 50, guidance 7, shift 3, eps 0.8, L = 2,
# K in {2, ..., 7} (B in {6, ..., 56}); RMC on the chain (1, B).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."                                  # the repository root
DEVICES="${DEVICES:-cuda:0}"
OUT="${OUT:-results/dgrs/section-5-3-latent-space}"
run="$OUT/sd3_n100_eps0.8_budget"

cell() {  # output folder, then options of specdiff.generate.sd3
  local out=$1; shift
  if [[ -f "$out/meta.json" ]]; then echo "skip $out"; return; fi
  echo "run  $out"
  python -m specdiff.generate.sd3 --config "$HERE/config-sd3.json" --devices $DEVICES \
    --parallel images --prompt-cache "$OUT/prompt-cache" --out "$out" "$@"
}

cell "$run/plain-target" --rule target
for K in 2 3 4 5 6 7; do
  for rule in d-grs rmc; do
    cell "$run/K${K}_L2/$rule" --rule "$rule" --branching "$K" --lookahead 2 --sample-batch 4
  done
done

python -m specdiff.plotting.speedup --root "$OUT" --x k --title "" --out "$OUT/figure-5"
python -m specdiff.metrics.clip --device "${DEVICES%% *}" --prompts data/coco30k_val2014.txt \
  --baseline "$run/plain-target" --samples "$run/plain-target" "$run"/K*_L2/* \
  --output "$run/clip.json"
