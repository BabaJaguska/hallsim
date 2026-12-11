#!/bin/zsh
# Every cell of the splitting grid in two fresh processes: one that starts
# with an empty compilation cache and one that finds the cache it left.
# Waits for mains power. Usage: first_run_cost.sh OUT.jsonl CACHE_ROOT
OUT=$1
CACHE_ROOT=$2
: > $OUT
waited=0
until pmset -g batt | head -1 | grep -q "AC Power"; do
  if (( waited == 0 )); then echo "$(date +%T) on battery, waiting for mains power"; fi
  sleep 30
  waited=$((waited + 30))
  if (( waited > 14400 )); then echo "gave up waiting for mains power"; exit 2; fi
done
echo "$(date +%T) power at start: $(pmset -g batt | head -1)"
ps -Ao pcpu,comm -r | head -6

cell() {
  local dir=$CACHE_ROOT/$1-$2-$3-${4:-plain}
  rm -rf $dir
  for session in first later; do
    FIRST_RUN_SESSION=$session HALLSIM_COMPILATION_CACHE_DIR=$dir PYTHONPATH=. \
      caffeinate -i .venv/bin/python scripts/benchmarking/first_run_cost.py $1 $2 $3 $4 | tee -a $OUT
  done
}

cell one unsplit 0
cell whole lie_interp 12 validate
for grouping in whole cut; do
  for step in 12 6 2 0.5; do
    for method in lie_interp lie_held strang_held sweeps2 sweeps3; do
      cell $grouping $method $step
    done
  done
done
echo "$(date +%T) power at end: $(pmset -g batt | head -1)"
