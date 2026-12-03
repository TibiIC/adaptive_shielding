#!/bin/bash
# v2 reruns on gpu16 (1 worker, nice 10): one process per run, CH8_SEMANTICS=v2, retrained agents.
source /vol/bitbucket/tg4018/ch8_minepump/ch8/env_gpu16.sh
export CH8_SEMANTICS=v2 CH8_MODELS=$R/results/ch8_overnight/models_nofinal/minepump
O=$R/results/ch8_overnight/v2; mkdir -p $O/logs
[ -e $CH8_MODELS/dqn_none ] || ln -s $R/results/ch8_overnight/models/minepump/dqn_none $CH8_MODELS/dqn_none
for m in "$@"; do for S in S1 S2; do for k in 0 1 2 3 4 5 6 7 8 9; do
  sub=minepump; [[ $m == *live* ]] && sub=minepump_live
  [ -f $O/$sub/$S/runs/${m}_seed${k}.csv.gz ] && continue
  if nice -n 10 python -m ch8.deploy_minepump --method $m --schedule $S --seed $k --out $O > $O/logs/${m}_${S}_${k}.log 2>&1; then echo "OK $m $S $k $(date +%H:%M)"; else echo "FAIL $m $S $k $(date +%H:%M)"; fi
done; done; done
echo V2_DONE $(date +%H:%M)
