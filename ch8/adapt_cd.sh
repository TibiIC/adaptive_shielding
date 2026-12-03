#!/bin/bash
# C+D adaptation (Tibi, 3 Dec): the artifact's experiments/adapt.sh with the ch8 patch (ch8/artifact_patch, diff in
# ch8_patch.diff) mounted read-only over the image's files. C: SPEC_REPAIR_NO_SAME_STEP=1; D: SPEC_REPAIR_ONLINE_TRACE.
#   ch8/adapt_cd.sh <case name> [label]       (case dir: results/ch8_overnight/adaptation/case_study_3/<name>)
#   STRICT=1 ch8/adapt_cd.sh ...               (D': env dead ends are not wins for the system)
set -e
H=$HOME/Documents/PhD/adaptive_shielding
R=$H/results/ch8_overnight/adaptation
P=$H/ch8/artifact_patch/code
NAME=$1
LABEL=${2:-${1}_cd}
C=/opt/artifact/code
docker run --rm --platform linux/amd64 --cpus 2 --memory 6g \
  -e SPEC_REPAIR_JVM_HEAP=4g -e SEARCH_SECONDS="${SEARCH_SECONDS:-3600}" \
  -e SPEC_REPAIR_NO_SAME_STEP=1 -e SPEC_REPAIR_ONLINE_TRACE=/mine/violation_trace_0.txt \
  -e SPEC_REPAIR_ONLINE_STRICT="${STRICT:-0}" \
  -v "$P/spec_repair/components/new_spec_encoder.py:$C/spec_repair/components/new_spec_encoder.py:ro" \
  -v "$P/spec_repair/components/oracles/spectra_gr1_oracle.py:$C/spec_repair/components/oracles/spectra_gr1_oracle.py:ro" \
  -v "$P/scripts/online_check.py:$C/scripts/online_check.py:ro" \
  -v "$R/case_study_3/$NAME:/mine:ro" -v "$R/out:/out" spec-repair-tosem:latest \
  bash experiments/adapt.sh --spec /mine/original.spectra --trace /mine/violation_trace_0.txt --learner fastlas \
  --out "/out/$LABEL"
