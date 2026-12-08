#!/usr/bin/env bash
# Reviewer question: deterministic Euler ODE (eps=0) vs the eps=0.8
# Euler-Maruyama target that D-GRS samples exactly, at matched NFE, on SD3.5.
#
#     GPUS=0,1 bash papers/accelerating-diffusion-sampling-via-speculative-draft-trees/rebuttal-ode-vs-sde/run.sh
#
# Phases run in priority order and each is CLIP-scored as soon as it finishes,
# so the table the reviewer asked for exists after phase 1:
#
#   1  ODE T=42 (reviewer's budget), T=44 (measured D-GRS K=6,L=2 budget:
#      41.5 rounds + 2 endpoints), T=50; SDE eps=0.8 T=50 (the D-GRS target)
#   2  SDE eps=0.8 at T=42, 44: what the same NFE buys without speculation
#   3  quality-vs-NFE curve, ODE and SDE at T in {10, 20, 28, 35}
#   4  churn sweep: target and D-GRS K=6,L=2 at eps in {0.25, 0.5}, T=50
#   5  phase-1 methods again on the first 1000 captions, for tighter intervals
#   6  where the curve bends: ODE and SDE at T in {4, 6, 8, 15}
#
# Every method uses caption i and noise seed SEED+i, so all cells of a root pair
# image by image with each other and with the existing D-GRS cells in
# DGRS_CELLS. Methods run one per GPU in parallel; finished methods are skipped, so
# the script is resumable. PHASES=1 runs only phase 1.

set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
PYTHON="${PYTHON:-python}"
NETWORK="${NETWORK:-stabilityai/stable-diffusion-3.5-medium}"
PROMPTS="${PROMPTS:-$REPO/data/coco30k_val2014.txt}"
GPUS="${GPUS:-0,1}"
PHASES="${PHASES:-1 2 3 4 5}"
SEED="${SEED:-0}"
GUIDANCE="${GUIDANCE:-7.0}"
RESOLUTION="${RESOLUTION:-512}"
SHIFT="${SHIFT:-3.0}"
SAMPLE_BATCH="${SAMPLE_BATCH:-16}"
FORWARD_BATCH="${FORWARD_BATCH:-32}"
DECODE_BATCH="${DECODE_BATCH:-8}"
MIN_FREE_MIB="${MIN_FREE_MIB:-20000}"
OUT_BASE="${OUT_BASE:-$REPO/results/dgrs/rebuttal-ode-vs-sde}"
PROMPT_CACHE="${PROMPT_CACHE:-$REPO/results/dgrs/rebuttal-ode-vs-sde/prompt-cache}"
export HF_HUB_CACHE_CLIP="${HF_HUB_CACHE_CLIP:-${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}}"
# Existing eps=0.8, T=50 D-GRS cells on the same 100 captions (Section 5.3),
# scored alongside phase 1 so the table has the D-GRS row without regenerating it.
DGRS_CELLS="${DGRS_CELLS-$REPO/results/dgrs/section-5-3-latent-space/sd3_n100_eps0.8_budget/K6_L2/d-grs}"
# D-GRS protocol of the leaves/match-budget K=6,L=2 cell, reused in phase 4.
DGRS_SAMPLER_CONFIG="${DGRS_SAMPLER_CONFIG:-}"
[[ -n $DGRS_SAMPLER_CONFIG ]] || DGRS_SAMPLER_CONFIG='{"prefetch": "nearest", "evaluate_leaves": true}'
DGRS_MATCH="${DGRS_MATCH:-budget}"
DGRS_SAMPLE_BATCH="${DGRS_SAMPLE_BATCH:-35}"

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
fail() { printf '[%s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }

[[ -f "$PROMPTS" ]] || fail "prompts file not found: $PROMPTS"
for g in ${GPUS//,/ }; do
  free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g")" \
    || fail "cannot query GPU $g"
  log "gpu $g: ${free} MiB free"
  (( free >= MIN_FREE_MIB )) || fail "GPU $g has < ${MIN_FREE_MIB} MiB free"
done
cd "$REPO"

# One method per line: "<n> <rule> <eps> <T> [<K> <L>]".
phase_methods() {
  case "$1" in
    1) printf '%s\n' "100 target 0 42" "100 target 0 44" "100 target 0 50" "100 target 0.8 50" ;;
    2) printf '%s\n' "100 target 0.8 42" "100 target 0.8 44" ;;
    3) for T in 10 20 28 35; do printf '%s\n' "100 target 0 $T" "100 target 0.8 $T"; done ;;
    4) printf '%s\n' "100 target 0.25 50" "100 target 0.5 50" \
                     "100 d-grs 0.25 50 6 2" "100 d-grs 0.5 50 6 2" ;;
    5) printf '%s\n' "1000 target 0 42" "1000 target 0 44" "1000 target 0 50" "1000 target 0.8 50" ;;
    6) for T in 4 6 8 15; do printf '%s\n' "100 target 0 $T" "100 target 0.8 $T"; done ;;
    *) fail "unknown phase $1" ;;
  esac
}

method_dir() {   # n rule eps T [K L]
  local root="$OUT_BASE/n$1"
  if [[ "$2" == "target" ]]; then echo "$root/target_eps$3_T$4"
  else echo "$root/$2_K$5_L$6_eps$3_T$4"; fi
}

run_method() {   # gpu n rule eps T [K L]
  local gpu="$1"; shift
  local n="$1" rule="$2" eps="$3" T="$4" K="${5:-}" L="${6:-}" out
  out="$(method_dir "$@")"
  local extra=(--sample-batch "$SAMPLE_BATCH")
  if [[ "$rule" != "target" ]]; then
    extra=(--branching "$K" --lookahead "$L" --match "$DGRS_MATCH"
           --sampler-config "$DGRS_SAMPLER_CONFIG" --sample-batch "$DGRS_SAMPLE_BATCH")
  fi
  mkdir -p "$out"
  log "gpu $gpu: $rule eps=$eps T=$T n=$n ${K:+K=$K L=$L} -> $out"
  "$PYTHON" -m specdiff.generate.sd3 \
    --network "$NETWORK" --prompts "$PROMPTS" --rule "$rule" \
    --num-samples "$n" --num-steps "$T" --eps "$eps" --s-noise 1.0 --shift "$SHIFT" \
    --guidance-scale "$GUIDANCE" --resolution-px "$RESOLUTION" --dtype bfloat16 \
    --seed "$SEED" --forward-batch "$FORWARD_BATCH" --decode-batch "$DECODE_BATCH" \
    --encode-device cpu --prompt-cache "$PROMPT_CACHE" "${extra[@]}" \
    --device "cuda:$gpu" --out "$out" \
    > "$out/generate.log" 2>&1
}

# A worker per GPU pulls methods off the phase list; mkdir is the atomic claim.
worker() {   # gpu claims_dir methods_file
  local gpu="$1" claims="$2" methods="$3" line out
  while read -r line; do
    out="$(method_dir $line)"
    [[ -f "$out/samples.pt" && -f "$out/meta.json" ]] && continue
    mkdir "$claims/$(basename "$(dirname "$out")")_$(basename "$out")" 2>/dev/null || continue
    if run_method "$gpu" $line; then
      log "done $(basename "$out"): $("$PYTHON" -c "import json,sys; m=json.load(open(sys.argv[1])); print(f\"{m['seconds']:.0f}s speedup {m['mean_isolated_speedup']:.3f}\")" "$out/meta.json")"
    else
      log "FAILED $(basename "$out") -- see $out/generate.log"
      touch "$claims/FAILED"
    fi
  done < "$methods"
}

score() {   # n
  local root="$OUT_BASE/n$1" cells=() baseline
  baseline="$root/target_eps0.8_T50"
  if [[ "$1" == 100 ]]; then
    # clip.py writes clip.json into every cell it scores, so the existing
    # cells are mirrored here (meta copied, samples symlinked) and stay as-is.
    local c m
    for c in $DGRS_CELLS; do
      [[ -f "$c/samples.pt" ]] || continue
      m="$root/existing_$(basename "$(dirname "$(dirname "$(dirname "$c")")")")_$(basename "$c")_$(basename "$(dirname "$c")")"
      mkdir -p "$m"; cp -n "$c/meta.json" "$m/meta.json"; ln -sfn "$c/samples.pt" "$m/samples.pt"
    done
  fi
  for c in "$root"/*/; do [[ -f "$c/samples.pt" ]] && cells+=("${c%/}"); done
  log "CLIP scoring ${#cells[@]} cells in $root (paired against $(basename "$baseline"))"
  HF_HUB_CACHE="$HF_HUB_CACHE_CLIP" "$PYTHON" -m specdiff.metrics.clip \
    --samples "${cells[@]}" --baseline "$baseline" \
    --model openai/clip-vit-large-patch14 --dtype float32 --batch-size 32 \
    --device "cuda:${GPUS%%,*}" --output "$root/clip_report.json" \
    > "$root/clip_report.log" 2>&1 || fail "CLIP scoring failed -- see $root/clip_report.log"
  "$PYTHON" papers/accelerating-diffusion-sampling-via-speculative-draft-trees/rebuttal-ode-vs-sde/table.py "$root/clip_report.json" \
    | tee "$root/summary.txt"
}

for phase in $PHASES; do
  claims="$OUT_BASE/.claims/phase$phase"; rm -rf "$claims"; mkdir -p "$claims"
  methods="$claims/methods.txt"; phase_methods "$phase" > "$methods"
  log "phase $phase: $(wc -l < "$methods") methods on GPUs $GPUS"
  pids=()
  for g in ${GPUS//,/ }; do worker "$g" "$claims" "$methods" & pids+=($!); done
  wait "${pids[@]}"
  [[ -f "$claims/FAILED" ]] && fail "phase $phase had failed methods; fix them and rerun"
  n="$(head -1 "$methods" | cut -d' ' -f1)"
  score "$n"
done
log "all requested phases complete"
