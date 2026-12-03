#!/bin/bash
# gpu16: ch8/deploy_seaquest_batch.sh <checkpoint steps, e.g. 1000000>   (1 CPU thread, nice 10)
R=/vol/bitbucket/tg4018/ch8_seaquest
K=$1; N=${N:-15000}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
cd $R/code
run() { nice -n 10 $R/venv/bin/python ch8/deploy_seaquest.py --model $1 --shield $2 --seed $3 --n $N --label $4 --out $R/deploy_ckpt$K 2>&1 | tail -1; }
for seed in 0 1 2; do
  run $R/runs/ppo_none_seed_0/ckpt_${K}_steps.zip none $seed ppo_none__none
  for sh in static adaptive-python repaired naive none; do
    run $R/runs/ppo_static_seed_0/ckpt_${K}_steps.zip $sh $seed ppo_static__$sh
  done
done
echo BATCH_DONE $K
