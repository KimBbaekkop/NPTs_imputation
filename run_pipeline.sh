#!/usr/bin/env bash
# Wait for training (and baselines) to finish -> DDPM inference -> evaluation.
#
#   nohup bash run_pipeline.sh > pipeline.log 2>&1 &
#   tail -f pipeline.log
#
# Put this file in the folder that has train_ddpm.sh and test_ddpm.sh.
# EVAL_DIR is the folder of run_all_eval.sh (default: same folder).
# The pipeline stops (and does NOT start the evaluation) if inference failed or
# DDPM results are incomplete, so the evaluation never runs on partial results.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

EVAL_DIR="${EVAL_DIR:-$SCRIPT_DIR}"
RESULTS_ROOT="${RESULTS_ROOT:-experiments/imputed}"   # same as OUTPUT_ROOT of test_ddpm.sh
DATANAMES="${DATANAMES:-adni naccmmse naccmoca oasis}"
SEEDS="${SEEDS:-42 43 44}"
METHOD_NAME="${METHOD_NAME:-ddpm}"
FRESH_C2ST="${FRESH_C2ST:-1}"     # 1 = delete the C2ST cache first (results changed)
WAIT_FOR="${WAIT_FOR:-train_ddpm.sh train_ddpm.py run_baselines.py}"   # processes to wait for

ts() { date '+%m-%d %H:%M:%S'; }

# 1. wait until training (and the baselines) are done
for proc in $WAIT_FOR; do
  if pgrep -f "$proc" > /dev/null; then
    echo "[$(ts)] waiting for $proc to finish ..."
    while pgrep -f "$proc" > /dev/null; do sleep 60; done
    echo "[$(ts)] $proc finished"
  fi
done

# 2. DDPM inference (DDIM 100 -> experiments/imputed/seed*/<data>/ddpm)
echo "[$(ts)] start inference"
if ! DATANAMES="$DATANAMES" SEEDS="$SEEDS" bash test_ddpm.sh; then
  echo "[$(ts)] inference had failures -> evaluation NOT started (see logs/test/)"
  exit 1
fi

# 3. every DDPM setting must be there: datasets x seeds x 3 mechanisms x 3 rates
expected=$(( $(wc -w <<< "$DATANAMES") * $(wc -w <<< "$SEEDS") * 9 ))
found=0
for ds in $DATANAMES; do
  for s in $SEEDS; do
    found=$(( found + $(ls "$RESULTS_ROOT"/seed"$s"/"$ds"/"$METHOD_NAME"/rate*/*/metrics_summary.json 2>/dev/null | wc -l) ))
  done
done
echo "[$(ts)] DDPM results: ${found}/${expected}"
if (( found < expected )); then
  echo "[$(ts)] incomplete (missing checkpoints?) -> evaluation NOT started"
  exit 1
fi

# 4. evaluation
cd "$EVAL_DIR"
if [[ "$FRESH_C2ST" == "1" ]]; then
  OUT_DIR="${OUT:-evaluation_results}"
  echo "[$(ts)] removing old C2ST cache: $OUT_DIR/c2st/cache"
  rm -rf "$OUT_DIR/c2st/cache"
fi
echo "[$(ts)] start evaluation"
bash run_all_eval.sh
status=$?
echo "[$(ts)] pipeline finished (evaluation exit code $status)"
exit $status