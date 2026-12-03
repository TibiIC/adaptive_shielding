#!/bin/bash
# SUPERSEDED (3 Dec, 12:07): the rebuilt image ignores SPEC_REPAIR_RUN_DATE and names outputs by run; use ch8/adapt.sh.
# Kept because it produced the overnight adaptations (outputs under adaptation/out/case_study_3/*_2026-12-03).
# Run the TOSEM artifact (image spec-repair-tosem:latest, unmodified) on one case study:
# search (FastLAS, OGIS, 1 h limit) + final step merge(filterPreferred).
#   ch8/adapt_docker.sh <name>     (case study dir: results/ch8_overnight/adaptation/case_study_3/<name>)
set -e
R=$HOME/Documents/PhD/adaptive_shielding/results/ch8_overnight/adaptation
NAME=$1
mkdir -p "$R/out"
docker run --rm --platform linux/amd64 --cpus 2 --memory 6g \
  -e SPEC_REPAIR_JVM_HEAP=4g -e SPEC_REPAIR_RUN_DATE=2026-12-03 \
  -v "$R/case_study_3/$NAME:/opt/artifact/code/input-files/case-studies/spectra/case_study_3/$NAME:ro" \
  -v "$R/out:/opt/artifact/code/tests/test_files/out" \
  spec-repair-tosem:latest bash -c "
    bash experiments/run_search.sh $NAME 0 fastlas &&
    bash experiments/run_final_step.sh code/tests/test_files/out/case_study_3/${NAME}_trace0_fastlas_ogis_2026-12-03"
