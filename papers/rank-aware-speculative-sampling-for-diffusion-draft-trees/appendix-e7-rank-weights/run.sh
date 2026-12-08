#!/bin/bash
# RASS paper, Appendix E.7, Table 20: rank-weight ablation (target calls only).
# RASS with LP / top-rank / uniform weights,
# plus D-GRS and RMC on EDM; RASS LP / top-rank / uniform on SD3.5 512.
# 100 images, every method evaluates the leaves, delta logged at every node.
# DRY=1 writes jobs.txt only.
#
#     GPUS="0 1 2 3" bash papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e7-rank-weights/run.sh
#
# One job per line of jobs.txt; one worker per GPU in GPUS takes the next free
# job. A job that has a claim folder is not started again.

cd "$(dirname "$0")/../../.."      # the repository root
PY="${PYTHON:-python}"
OUT=$PWD/results/ablation_rank
GPUS=${GPUS:-0 1 2 3 4 5 6 7}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
mkdir -p $OUT/claims $OUT/logs

EDM="--num-steps 100 --labels auto --num-samples 100 --chunk 50"
SD3="--network stabilityai/stable-diffusion-3.5-medium \
 --prompts data/coco30k_val2014.txt \
 --prompt-cache $PWD/results/prompt-cache_sd3_512 --num-samples 100 --num-steps 50 \
 --eps 0.8 --shift 3 --guidance-scale 7 --resolution-px 512 --dtype bfloat16 --forward-batch 32"

edm() {  # dataset eps tree
  case $1 in
    cifar) net=edm/edm-cifar10-32x32-cond-vp.pkl; fb=1024 ;;
    ffhq)  net=edm/edm-ffhq-64x64-uncond-vp.pkl;  fb=256 ;;
  esac
  echo "edm_$1_e$2_${3/:/_} papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e7-rank-weights/ablation_rank_policy_edm.py --trees $3 \
 --network $net --eps $2 --forward-batch $fb $EDM --out $OUT/$1_e$2"
}
sd3() {  # tree method chunks
  step=$(( (100 + $3 - 1) / $3 ))
  for ((a = 0; a < 100; a += step)); do
    b=$(( a + step < 100 ? a + step : 100 ))
    echo "sd3_${1/:/_}_${2/@/_}_p$a-$b papers/rank-aware-speculative-sampling-for-diffusion-draft-trees/appendix-e7-rank-weights/ablation_rank_policy_sd3.py --trees $1 \
 --methods $2 --prompt-range $a:$b $SD3 --out $OUT/sd3_512"
  done
}

# EDM first, then SD3.5 (K = 5, 6 at L = 3 dropped: about 60% of the SD3.5
# time). Longest first in each part. SD3.5 chunks: about 3 GPU-hours each on a
# free GPU.
{
  for e in 0.1 0.3 0.6; do edm ffhq $e 4:4; done
  for e in 0.1 0.3 0.6; do edm cifar $e 4:4; edm ffhq $e 3:4; done
  for e in 0.1 0.3 0.6; do
    edm cifar $e 3:4; edm ffhq $e 2:5; edm cifar $e 2:5; edm ffhq $e 2:3; edm cifar $e 2:3
  done
  for method in rass@optimized rass@max rass@uniform; do sd3 4:3 $method 3; done
  for method in rass@optimized rass@max rass@uniform; do
    sd3 6:2 $method 2; sd3 3:3 $method 2; sd3 5:2 $method 2; sd3 4:2 $method 1
    sd3 2:3 $method 1; sd3 3:2 $method 1; sd3 2:2 $method 1
  done
} > ${JOBS:-$OUT/jobs.txt}
echo "$(date '+%F %T') $(wc -l < $OUT/jobs.txt) jobs on GPUs $GPUS"
[ -n "$DRY" ] && exit 0

worker() {  # gpu
  while read -r id script args; do
    mkdir $OUT/claims/$id 2>/dev/null || continue
    echo "$(date '+%F %T') gpu$1 start $id"
    CUDA_VISIBLE_DEVICES=$1 $PY $script $args --device cuda:0 < /dev/null > $OUT/logs/$id.log 2>&1
    rc=$?
    echo $rc > $OUT/claims/$id/exit
    echo "$(date '+%F %T') gpu$1 finished $id ($rc)"
  done < $OUT/jobs.txt
}
for g in $GPUS; do worker $g & sleep 20; done
wait
echo "$(date '+%F %T') ablation queue done"
