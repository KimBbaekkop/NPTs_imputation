#!/usr/bin/env bash
# Run every evaluation script.
#
#   bash evaluation/run_all_eval.sh                       # everything
#   STEPS="cutoff c2st" bash evaluation/run_all_eval.sh    # only some steps
#   DATASETS="adni" bash evaluation/run_all_eval.sh        # one dataset
#
# The CPU metrics run in parallel; C2ST is split over the GPUs (JOBS_PER_GPU
# processes each) and resumes from its cache if interrupted.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"   # repository root
cd "$ROOT_DIR"

ROOT="${ROOT:-experiments/imputed}"
DATASETS_ROOT="${DATASETS_ROOT:-$ROOT_DIR/datasets}"
OUT="${OUT:-evaluation_results}"
DATASETS="${DATASETS:-adni naccmmse naccmoca oasis}"
METHODS="${METHODS:-ddpm remasker missforest mice knn mean median}"
SEEDS="${SEEDS:-42 43 44}"
GPUS="${GPUS:-0 1 2 3}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
STEPS="${STEPS:-pointwise distribution cutoff cohen_d histograms c2st}"

COMMON=(--root "$ROOT" --datasets-root "$DATASETS_ROOT" --datasets $DATASETS
        --methods $METHODS --seeds $SEEDS)
LOG_DIR="$OUT/logs"
mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

has() { [[ " $STEPS " == *" $1 "* ]]; }

pids=()
for step in pointwise distribution cutoff cohen_d histograms; do
  if has "$step"; then
    echo "[$(date '+%H:%M:%S')] start $step  (log: $LOG_DIR/$step.log)"
    python "evaluation/eval_${step}.py" "${COMMON[@]}" --out "$OUT/$step" > "$LOG_DIR/$step.log" 2>&1 &
    pids+=($!)
  fi
done

if has c2st; then
  shards=()
  for gpu in $GPUS; do
    for slot in $(seq 1 "$JOBS_PER_GPU"); do shards+=("$gpu"); done
  done
  n=${#shards[@]}
  echo "[$(date '+%H:%M:%S')] start c2st on $n processes (GPUs: $GPUS)"
  for i in "${!shards[@]}"; do
    python evaluation/eval_c2st.py "${COMMON[@]}" --out "$OUT/c2st" --shard "$i/$n" \
      --device "cuda:${shards[$i]}" > "$LOG_DIR/c2st_shard$i.log" 2>&1 &
    pids+=($!)
  done
fi

fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
if (( fail )); then
  echo "Some steps failed; see $LOG_DIR/*.log" >&2
fi

if has c2st; then
  python evaluation/eval_c2st.py "${COMMON[@]}" --out "$OUT/c2st" --aggregate-only \
    > "$LOG_DIR/c2st_aggregate.log" 2>&1 || fail=1
fi

grep -h "^\[SAVE\]" "$LOG_DIR"/{pointwise,distribution,cutoff,cohen_d,histograms,c2st_aggregate}.log 2>/dev/null || true
exit $fail