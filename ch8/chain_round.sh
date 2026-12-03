#!/bin/bash
# One re-adaptation round: ch8/chain_round.sh <from controller> <round k>  -> controllers chain_<k>_<i>
source "$(dirname "$0")/env.sh"
A=results/ch8_overnight/adaptation
prev=$1; k=$2; name=chain_$k
python -m ch8.make_trace --spec $prev --kind any --v1 --name mp_$name --seeds 400 --post 3 2>&1 | grep -v "GC cycle\|Garbage"
start=$(date +%s)
ch8/adapt_docker.sh mp_$name
echo "ADAPT_SECONDS $name $(( $(date +%s) - start ))"
D=$A/out/case_study_3/mp_${name}_trace0_fastlas_ogis_2026-12-03/preferred_merged_specs
ls $D/*.spectra > /dev/null 2>&1 || { echo "NO_SPEC $name"; exit 0; }
for f in $D/*.spectra; do
  i=$(basename $f .spectra | sed 's/spec_//'); O=results/ch8_overnight/controllers/minepump/${name}_$i
  mkdir -p $O && cp $f $O/spec.spectra && python ch8/strip_f.py $O/spec.spectra $O/spec_synth.spectra
  java -jar bin/spectra-cli.jar -i $O/spec_synth.spectra --jtlv -s --static -o $O 2>&1 | grep "Result\|Error" | tail -1
  [ -f $O/controller.trans.bdd ] && python -m ch8.probe_deadlock ${name}_$i 2>&1 | grep FIRST_DEADLOCK
done
echo ROUND_DONE $name
