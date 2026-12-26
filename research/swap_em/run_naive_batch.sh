#!/usr/bin/env bash
# The naive runs for the cleaning-vs-encodings attribution (RESEARCH_PROGRESS.md), in order, with idle sleep
# blocked for the duration (lid close still sleeps). Skips a run whose output already exists.
#     bash research/swap_em/run_naive_batch.sh
set -u
cd "$(dirname "$0")/../.."
LOG=logs/swap_em/naive
OUT=cache/swap_em/naive
mkdir -p "$LOG"

python -c "
import ctypes, time
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
while True: time.sleep(60)
" &
AWAKE=$!
trap 'kill $AWAKE 2>/dev/null' EXIT

run() {   # tag seed test...
  local tag=$1 seed=$2; shift 2
  if [ -f "$OUT/${tag}_s${seed}.parquet" ]; then echo "$tag s$seed: exists, skipping"; return; fi
  local t0=$(date +%s)
  echo "$(date '+%H:%M:%S') $tag s$seed: start"
  PYTHONIOENCODING=utf-8 python -u research/swap_em/run_naive.py --test "$@" --seed "$seed" > "$LOG/${tag}_s${seed}.log" 2>&1
  local rc=$?
  echo "$(date '+%H:%M:%S') $tag s$seed: exit $rc, $(( ($(date +%s) - t0) / 60 )) min"
  [ $rc -eq 0 ] || exit $rc
}

run holdout 42 2025-01 2025-07
run 2025-02 42 2025-02
run 2025-08 42 2025-08
run 2025-10 42 2025-10
run holdout 7 2025-01 2025-07
echo "all done"
