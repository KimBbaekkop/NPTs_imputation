#!/usr/bin/env bash
# Participant-level permutation test for the C2ST (B = 199), sharded on one GPU.
#   bash run_c2st_perm.sh            (DEVICE=cuda:3 JOBS=3 by default; resumes from cache)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
DEVICE="${DEVICE:-cuda:3}"
JOBS="${JOBS:-3}"
LOG_DIR=evaluation_results/logs
mkdir -p "$LOG_DIR"
echo "[$(date '+%m-%d %H:%M:%S')] start c2st_perm on $DEVICE x $JOBS"
pids=()
for i in $(seq 0 $((JOBS - 1))); do
  python eval_c2st_perm.py --shard "$i/$JOBS" --device "$DEVICE" > "$LOG_DIR/c2st_perm_shard$i.log" 2>&1 &
  pids+=($!)
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
python eval_c2st_perm.py --aggregate-only > "$LOG_DIR/c2st_perm_aggregate.log" 2>&1 || fail=1
echo "[$(date '+%m-%d %H:%M:%S')] finished c2st_perm (fail=$fail)"
exit $fail
