#!/bin/bash
# usage: ch8/run_jobs.sh <jobfile> <parallel> ; each line of jobfile: <name>\t<command>
source "$(dirname "$0")/env.sh"
export LOG=results/ch8_overnight/logs
mkdir -p $LOG
disk_ok() { [ "$(df -k /System/Volumes/Data | awk 'NR==2{print $4}')" -gt 3145728 ]; }
run_line() {
  until disk_ok; do echo "WAIT disk <3GB $(date +%H:%M)"; sleep 60; done
  name="${1%%$'\t'*}"; cmd="${1#*$'\t'}"
  if bash -c "$cmd" > "$LOG/$name.log" 2>&1; then echo "OK $name $(date +%H:%M)"; else echo "FAIL $name $(date +%H:%M)"; fi
}
export -f run_line disk_ok
tr '\n' '\0' < "$1" | xargs -0 -P "$2" -I{} bash -c 'run_line "$1"' _ {}
