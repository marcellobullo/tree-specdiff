#!/bin/bash
# RASS paper, Appendix E.6, Tables 18-19: the cache-policy ablation (target calls only).
# CIFAR-10 K2 L5 eps 0.3: the three parent methods (nearest methods imported from
# results/ablation_rank with import_rank_logs.py). SD3.5 K6 L2: three parent
# methods and the D-GRS / RMC nearest methods (RASS nearest from the rank ablation),
# 4 chunks of 25 prompts each.
#
# Run Appendix E.7 first: its nearest-policy logs are imported here.
#
#     GPUS="0 1 2 3" bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e6-trajectory/run.sh

cd "$(dirname "$0")/../../.."      # the repository root
PY="${PYTHON:-python}"
GPUS=${GPUS:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
OUT=$PWD/results/ablation_parent_cache
mkdir -p $OUT/claims $OUT/logs
SD3="--network stabilityai/stable-diffusion-3.5-medium \
 --prompts data/coco30k_val2014.txt \
 --prompt-cache $PWD/results/prompt-cache_sd3_512 --num-samples 100 --num-steps 50 \
 --eps 0.8 --shift 3 --guidance-scale 7 --resolution-px 512 --dtype bfloat16 --forward-batch 32"
{
  for method in rass@optimized d-grs rmc; do
    echo "edm_cifar_${method//[@-]/_}_parent papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e6-trajectory/ablation_cache_edm.py --tree 2:5 \
 --methods $method:parent --chunk 50 --network edm/edm-cifar10-32x32-cond-vp.pkl --eps 0.3 \
 --forward-batch 1024 --num-steps 100 --labels auto --num-samples 100 --out $OUT/cifar_e0.3_K2_L5"
  done
  for method in rmc:parent d-grs:parent rass@optimized:parent rmc:nearest d-grs:nearest; do
    for a in 0 25 50 75; do
      echo "sd3_${method//[@:-]/_}_p$a papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e6-trajectory/ablation_cache_sd3.py --tree 6:2 \
 --methods $method --prompt-range $a:$((a + 25)) $SD3 --out $OUT/sd3_512_K6_L2"
    done
  done
} > $OUT/jobs.txt
echo "$(wc -l < $OUT/jobs.txt) jobs in $OUT/jobs.txt"
[ -n "$DRY" ] && exit 0

worker() {  # gpu
  while read -r id script args; do
    mkdir $OUT/claims/$id 2>/dev/null || continue
    echo "$(date '+%F %T') gpu$1 start $id"
    CUDA_VISIBLE_DEVICES=$1 $PY $script $args --device cuda:0 < /dev/null > $OUT/logs/$id.log 2>&1
    echo $? > $OUT/claims/$id/exit
  done < $OUT/jobs.txt
}
for g in $GPUS; do worker $g & sleep 20; done
wait
D=papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e6-trajectory
# The nearest-policy methods come from the rank ablation of Appendix E.7.
$PY $D/import_rank_logs.py --src results/ablation_rank/cifar_e0.3 --tree 2:5   --methods rass@optimized d-grs rmc --chunk 50 --out $OUT/cifar_e0.3_K2_L5
$PY $D/import_rank_logs.py --sd3 --src results/ablation_rank/sd3_512 --tree 6:2   --methods rass@optimized --out $OUT/sd3_512_K6_L2
$PY $D/analyze_cache_ablation.py
$PY $D/table18_gap_acceptance.py
