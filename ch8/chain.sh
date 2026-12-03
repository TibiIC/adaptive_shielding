#!/bin/bash
# Offline re-adaptation chain for violation 1: adapt, find the adapted spec's first deadlock, adapt again.
source "$(dirname "$0")/env.sh"
A=results/ch8_overnight/adaptation
prev=spec_v1_post3
python -m ch8.probe_deadlock $prev 2>&1 | grep FIRST_DEADLOCK
for k in 1 2 3 4 5; do
  name=chain_$k
  python -m ch8.make_trace --spec $prev --kind any --v1 --name mp_$name --seeds 400 --post 3 2>&1 | grep -v "GC cycle\|Garbage"
  start=$(date +%s)
  ch8/adapt_docker.sh mp_$name
  echo "ADAPT_SECONDS $name $(( $(date +%s) - start ))"
  S=$(ls $A/out/case_study_3/mp_${name}_trace0_fastlas_ogis_2026-12-03/preferred_merged_specs/*.spectra 2>/dev/null | head -1)
  [ -z "$S" ] && { echo "NO_SPEC $name"; break; }
  ch8/synth.sh $name $S | tail -1
  [ -f results/ch8_overnight/controllers/minepump/$name/controller.trans.bdd ] || { echo "UNREALISABLE_OR_FAILED $name"; break; }
  python -m ch8.probe_deadlock $name 2>&1 | grep FIRST_DEADLOCK | tee /dev/stderr | grep -q "\[None, None, None\]" && { echo "CHAIN_STABLE $name"; break; }
  prev=$name
done
echo CHAIN_DONE
