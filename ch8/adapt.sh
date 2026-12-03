#!/bin/bash
# Run the TOSEM artifact's experiments/adapt.sh (search with FastLAS, OGIS, then merge(filterPreferred)) on one
# case: results/ch8_overnight/adaptation/case_study_3/<name>/{original.spectra,violation_trace_0.txt}.
# Output: results/ch8_overnight/adaptation/out/<label>/{final_specs,preferred_merged_specs,search.log,...}.
#   ch8/adapt.sh <name> [label]                       (1 h limit; label defaults to <name>)
#   SEARCH_SECONDS=14400 ch8/adapt.sh <name> <name>_4h   (longer attempt, own output dir)
#   PRE_REBUILD=1 ch8/adapt.sh ...                    (image without adapt.sh: artifact-tosem mounted read-only)
set -e
R=$HOME/Documents/PhD/adaptive_shielding/results/ch8_overnight/adaptation
NAME=$1
LABEL=${2:-$1}
mkdir -p "$R/out"
EXTRA=()
if [[ -n "$PRE_REBUILD" ]]; then
  A=$HOME/Documents/PhD/artifact-tosem
  EXTRA=(-v "$A/code:/opt/artifact/code:ro" -v "$A/experiments:/opt/artifact/experiments:ro")
fi
docker run --rm --platform linux/amd64 --cpus 2 --memory 6g \
  -e SPEC_REPAIR_JVM_HEAP=4g -e SEARCH_SECONDS="${SEARCH_SECONDS:-3600}" "${EXTRA[@]}" \
  -v "$R/case_study_3/$NAME:/mine:ro" -v "$R/out:/out" spec-repair-tosem:latest \
  bash experiments/adapt.sh --spec /mine/original.spectra --trace /mine/violation_trace_0.txt --learner fastlas \
  --out "/out/$LABEL"
