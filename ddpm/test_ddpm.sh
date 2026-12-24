#!/usr/bin/env bash
# Test conditional DDPM imputers for every (dataset, seed, mechanism, rate),
# spread over several GPUs.
#
# A shared job queue feeds JOBS_PER_GPU workers on every GPU in GPUS; each
# worker takes the next job as soon as its previous one finishes. Settings
# whose metrics_summary.json already exists are skipped, so the script can be
# re-run after an interruption.
#
# Checkpoints follow train_ddpm.sh naming:
#   saved_models/<data>/ddpm_<data>_<scaler>_<MASK>_rate<R>_seed<S>[_<RUN_TAG>].pt
# Results use the same layout as the other methods:
#   experiments/imputed/seed<S>/<data>/<METHOD_NAME>/rate<R>/<MASK>/
# Logs:
#   logs/test/<METHOD_NAME>_<data>_<MASK>_rate<R>_seed<S>.log
#
# Examples:
#   bash ddpm/test_ddpm.sh                                        # DDIM 100 -> method ddpm
#   DATANAMES="adni oasis" RUN_TAG=v2 METHOD_NAME=ddpm_v2 bash ddpm/test_ddpm.sh
#   EXTRA_ARGS="--x0_clip_margin -1" bash ddpm/test_ddpm.sh   # no x0 clipping
#   SAMPLER=ddpm bash ddpm/test_ddpm.sh                           # full DDPM (1000 steps) -> method ddpm_full
#   SAMPLER=ddim SAMPLING_STEPS=50 DDIM_ETA=1 bash ddpm/test_ddpm.sh  # -> ddpm_ddim50_eta1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"   # repository root
cd "$ROOT_DIR"

GPUS="${GPUS:-0 1 2 3}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

DATANAMES="${DATANAMES:-naccmmse naccmoca adni oasis}"
SCALER="${SCALER:-standard}"
SEEDS="${SEEDS:-42 43 44}"          # training seeds -> seed<S> directories
RUN_TAG="${RUN_TAG:-}"              # same RUN_TAG as used in train_ddpm.sh
SAMPLER="${SAMPLER:-ddim}"          # ddim (default, 100 steps) | ddpm (all timesteps)
SAMPLING_STEPS="${SAMPLING_STEPS:-100}"  # DDIM steps (ignored for ddpm)
DDIM_ETA="${DDIM_ETA:-0}"           # DDIM: 0 deterministic, 1 DDPM-like noise
# Directory name next to median/mice/knn. Default depends on the sampler so
# DDPM and DDIM results never overwrite each other.
if [[ -z "${METHOD_NAME:-}" ]]; then
  # Main setting (DDIM, 100 steps, eta 0) -> "ddpm"; other samplers get their own name.
  if [[ "$SAMPLER" == "ddpm" ]]; then
    METHOD_NAME="ddpm_full"
  elif [[ "$SAMPLING_STEPS" == "100" && "$DDIM_ETA" =~ ^0*\.?0*$ ]]; then
    METHOD_NAME="ddpm"
  else
    METHOD_NAME="ddpm_ddim${SAMPLING_STEPS}"
    if [[ ! "$DDIM_ETA" =~ ^0*\.?0*$ ]]; then
      METHOD_NAME="${METHOD_NAME}_eta${DDIM_ETA//./p}"
    fi
  fi
fi
MASKS="${MASKS:-MCAR MAR MNAR}"
RATIOS="${RATIOS:-25 50 75}"
MASK_COUNT="${MASK_COUNT:-10}"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
SAMPLING_SEED="${SAMPLING_SEED:-42}"
# Keep this fixed across all runs: the sampling noise stream depends on it.
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-32768}"
EXTRA_ARGS="${EXTRA_ARGS:-}"        # extra test_ddpm.py arguments

MASK_ROOT_BASE="${MASK_ROOT_BASE:-$ROOT_DIR/datasets}"
OUTPUT_ROOT="${OUTPUT_ROOT:-experiments/imputed}"

# Limit CPU threads per process so parallel jobs do not fight over cores.
N_PROCS=$(( $(wc -w <<< "$GPUS") * JOBS_PER_GPU ))
THREADS_PER_JOB="${THREADS_PER_JOB:-$(( $(nproc) / N_PROCS ))}"
if (( THREADS_PER_JOB < 1 )); then THREADS_PER_JOB=1; fi
export OMP_NUM_THREADS="$THREADS_PER_JOB"
export MKL_NUM_THREADS="$THREADS_PER_JOB"
export OPENBLAS_NUM_THREADS="$THREADS_PER_JOB"
export NUMEXPR_NUM_THREADS="$THREADS_PER_JOB"

LOG_DIR="logs/test"
mkdir -p "$LOG_DIR"
QUEUE_DIR="$(mktemp -d)"
trap 'rm -rf "$QUEUE_DIR"' EXIT
JOBS="$QUEUE_DIR/jobs"
NEXT="$QUEUE_DIR/next"
LOCK="$QUEUE_DIR/lock"
FAILED="$QUEUE_DIR/failed"
FINISHED="$QUEUE_DIR/finished"
: > "$JOBS"; echo 1 > "$NEXT"; : > "$FAILED"; echo 0 > "$FINISHED"
START_TS=$(date +%s)

checkpoint_for() {  # dataname mask ratio seed
  local s="ddpm_${1}_${SCALER}_${2}_rate${3}_seed${4}"
  [[ -n "$RUN_TAG" ]] && s="${s}_${RUN_TAG}"
  echo "saved_models/${1}/${s}.pt"
}

# ---- build the job list ------------------------------------------------------
n_skip=0
missing=()
for DATANAME in $DATANAMES; do
  for SEED in $SEEDS; do
    for MASK in $MASKS; do
      for RATIO in $RATIOS; do
        CKPT="$(checkpoint_for "$DATANAME" "$MASK" "$RATIO" "$SEED")"
        OUT="${OUTPUT_ROOT}/seed${SEED}/${DATANAME}/${METHOD_NAME}/rate${RATIO}/${MASK}"
        if [[ ! -f "$CKPT" ]]; then
          missing+=("$CKPT")
          continue
        fi
        if [[ "$SKIP_EXISTING" == "1" && -f "${OUT}/metrics_summary.json" ]]; then
          n_skip=$((n_skip + 1))
          continue
        fi
        echo "$DATANAME $SEED $MASK $RATIO" >> "$JOBS"
      done
    done
  done
done
n_jobs=$(wc -l < "$JOBS")
echo "jobs to run: ${n_jobs} (skipped, already done: ${n_skip}; missing checkpoints: ${#missing[@]})"
echo "GPUs: ${GPUS} | workers per GPU: ${JOBS_PER_GPU} | CPU threads per job: ${THREADS_PER_JOB}"
echo "sampler=${SAMPLER} steps=${SAMPLING_STEPS} eta=${DDIM_ETA}"
echo "method=${METHOD_NAME} masks=${MASK_COUNT} samples=${NUM_SAMPLES} batch=${INFER_BATCH_SIZE} extra='${EXTRA_ARGS}'"
if (( ${#missing[@]} > 0 )); then
  echo "Missing checkpoints (training not finished?):"
  printf '  %s\n' "${missing[@]}"
fi
[[ "$n_jobs" -eq 0 ]] && exit 0

# ---- queue helpers -------------------------------------------------------------
next_job() {
  exec 9> "$LOCK"
  flock 9
  local i
  i=$(cat "$NEXT")
  echo $((i + 1)) > "$NEXT"
  flock -u 9
  sed -n "${i}p" "$JOBS"
}

fmt_hms() {
  local t="$1"
  printf '%dh%02dm' $((t / 3600)) $(((t % 3600) / 60))
}

report_progress() {
  exec 8> "${LOCK}.done"
  flock 8
  local d now el eta
  d=$(( $(cat "$FINISHED") + 1 ))
  echo "$d" > "$FINISHED"
  flock -u 8
  now=$(date +%s); el=$((now - START_TS))
  eta=$(( el * (n_jobs - d) / d ))
  echo "            progress ${d}/${n_jobs} | elapsed $(fmt_hms "$el") | ETA ~$(fmt_hms "$eta")"
}

worker() {
  local gpu="$1" slot="$2" line DATANAME SEED MASK RATIO CKPT NAME LOG
  while line="$(next_job)"; [[ -n "$line" ]]; do
    read -r DATANAME SEED MASK RATIO <<< "$line"
    CKPT="$(checkpoint_for "$DATANAME" "$MASK" "$RATIO" "$SEED")"
    NAME="${METHOD_NAME}_${DATANAME}_${MASK}_rate${RATIO}_seed${SEED}"
    LOG="${LOG_DIR}/${NAME}.log"
    echo "[$(date '+%H:%M:%S')] GPU${gpu}/${slot} START ${NAME}"
    # shellcheck disable=SC2086
    if python ddpm/test_ddpm.py \
        --dataname "$DATANAME" --gpu "$gpu" \
        --mask_type "$MASK" --ratio "$RATIO" \
        --scaler "$SCALER" --checkpoint "$CKPT" \
        --method_name "$METHOD_NAME" \
        --mask_root "${MASK_ROOT_BASE}/${DATANAME}/masks" \
        --output_root "$OUTPUT_ROOT" \
        --mask_count "$MASK_COUNT" --num_samples "$NUM_SAMPLES" \
        --seed "$SAMPLING_SEED" --batch_size "$INFER_BATCH_SIZE" \
        --sampler "$SAMPLER" --sampling_steps "$SAMPLING_STEPS" \
        --ddim_eta "$DDIM_ETA" \
        $EXTRA_ARGS \
        > "$LOG" 2>&1; then
      echo "[$(date '+%H:%M:%S')] GPU${gpu}/${slot} DONE  ${NAME}"
    else
      echo "[$(date '+%H:%M:%S')] GPU${gpu}/${slot} FAIL  ${NAME} (see ${LOG})"
      echo "$NAME" >> "$FAILED"
    fi
    report_progress
  done
}

pids=()
for gpu in $GPUS; do
  for slot in $(seq 1 "$JOBS_PER_GPU"); do
    worker "$gpu" "$slot" &
    pids+=($!)
  done
done
for pid in "${pids[@]}"; do wait "$pid" || true; done

echo
if [[ -s "$FAILED" ]]; then
  echo "Finished with $(wc -l < "$FAILED") failed run(s):"
  cat "$FAILED"
  exit 1
fi
echo "All ${n_jobs} test runs completed in $(fmt_hms $(( $(date +%s) - START_TS )))."