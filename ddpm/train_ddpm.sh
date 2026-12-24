#!/usr/bin/env bash
# Train one DDPM per (dataset, mechanism, rate, seed), spread over several GPUs.
#
# A shared job queue feeds JOBS_PER_GPU workers on every GPU in GPUS; each
# worker takes the next unstarted job as soon as its previous one finishes.
# Finished runs (metadata JSON present) are skipped, so the script can be
# re-run after an interruption.
#
# Checkpoints: saved_models/<dataname>/ddpm_<dataname>_<scaler>_<MASK>_rate<R>_seed<S>.pt
# Logs:        logs/train/<checkpoint stem>.log
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"   # repository root
cd "$ROOT_DIR"

GPUS="${GPUS:-0 1 2 3}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

# Limit CPU threads per training process. Without this, every process (and its
# torch / numpy / scipy calls) tries to use all cores, and the parallel jobs
# slow each other down badly, especially during MAR/MNAR mask generation.
N_PROCS=$(( $(wc -w <<< "$GPUS") * JOBS_PER_GPU ))
THREADS_PER_JOB="${THREADS_PER_JOB:-$(( $(nproc) / N_PROCS ))}"
if (( THREADS_PER_JOB < 1 )); then THREADS_PER_JOB=1; fi
export OMP_NUM_THREADS="$THREADS_PER_JOB"
export MKL_NUM_THREADS="$THREADS_PER_JOB"
export OPENBLAS_NUM_THREADS="$THREADS_PER_JOB"
export NUMEXPR_NUM_THREADS="$THREADS_PER_JOB"

# Larger datasets first, so the long runs start early and the queue ends evenly.
DATANAMES="${DATANAMES:-naccmmse naccmoca adni oasis}"
SEEDS="${SEEDS:-42 43 44}"
MASKS="${MASKS:-MCAR MAR MNAR}"
RATIOS="${RATIOS:-25 50 75}"

# Optional suffix for checkpoint names, e.g. RUN_TAG=v2. Use it when changing
# hyperparameters, otherwise SKIP_EXISTING skips runs that already have metadata.
RUN_TAG="${RUN_TAG:-}"

# Shared settings (same for every dataset).
TIMESTEPS="${TIMESTEPS:-1000}"
NOISE_SCHEDULE="${NOISE_SCHEDULE:-cosine}"   # cosine | linear
BETA_0="${BETA_0:-0.0001}"                    # linear schedule only
BETA_T="${BETA_T:-0.02}"                      # linear schedule only
NUM_WORKERS="${NUM_WORKERS:-0}"
SCALER="${SCALER:-standard}"
MLP_RATIO="${MLP_RATIO:-4.0}"
ACCUM_ITER="${ACCUM_ITER:-1}"
BETA1="${BETA1:-0.9}"
BETA2="${BETA2:-0.95}"
SAVE_INTERVAL="${SAVE_INTERVAL:-0}"

# Per-dataset settings. Any of EPOCHS, BATCH_SIZE, EMBEDDING_DIM, NUM_HEADS,
# DECODER_NUM_HEADS, ENCODER_DEPTH, DECODER_DEPTH, DROPOUT, WEIGHT_DECAY, BLR,
# MIN_LR, WARMUP_EPOCHS, EMA_DECAY set in the environment overrides the table
# for every dataset.
#
# Actual LR = BLR * BATCH_SIZE * ACCUM_ITER / 256 (see train_ddpm.py).
#
#                rows    feat  bs   steps/ep  epochs  ~opt steps  actual LR
#   naccmmse    43902    15    256    172      600     103k       5e-4
#   naccmoca    43905    17    256    172      600     103k       5e-4
#   adni         4180    16    128     33     1500      49k       3e-4
#   oasis        1117    22     64     18     3000      53k       2e-4
set_hparams() {
  local e b d h enc dec dr wd blr mlr wu ema
  case "$1" in
    #                         epochs bs  dim heads enc dec drop wd   blr  min_lr warmup ema
    naccmmse|naccmoca) read -r e b d h enc dec dr wd blr mlr wu ema <<< "600  256 64  4  4   4   0    0.01 5e-4 5e-6   30   0.9999" ;;
    adni)          read -r e b d h enc dec dr wd blr mlr wu ema <<< "1500 128 64  4  3   3   0.1  0.05 6e-4 3e-6   75   0.9995" ;;
    oasis)         read -r e b d h enc dec dr wd blr mlr wu ema <<< "3000 64  32  2  2   2   0.1  0.05 8e-4 2e-6   150  0.999"  ;;
    *) echo "No hyperparameters defined for dataset '$1'" >&2; return 1 ;;
  esac
  H_EPOCHS="${EPOCHS:-$e}"
  H_BATCH_SIZE="${BATCH_SIZE:-$b}"
  H_EMBEDDING_DIM="${EMBEDDING_DIM:-$d}"
  H_NUM_HEADS="${NUM_HEADS:-$h}"
  H_DECODER_NUM_HEADS="${DECODER_NUM_HEADS:-$h}"
  H_ENCODER_DEPTH="${ENCODER_DEPTH:-$enc}"
  H_DECODER_DEPTH="${DECODER_DEPTH:-$dec}"
  H_DROPOUT="${DROPOUT:-$dr}"
  H_WEIGHT_DECAY="${WEIGHT_DECAY:-$wd}"
  H_BLR="${BLR:-$blr}"
  H_MIN_LR="${MIN_LR:-$mlr}"
  H_WARMUP_EPOCHS="${WARMUP_EPOCHS:-$wu}"
  H_EMA_DECAY="${EMA_DECAY:-$ema}"
}

# Fail early on an unknown dataset name.
for DATANAME in $DATANAMES; do set_hparams "$DATANAME"; done

stem_for() {  # dataname mask ratio seed
  local s="ddpm_${1}_${SCALER}_${2}_rate${3}_seed${4}"
  [[ -n "$RUN_TAG" ]] && s="${s}_${RUN_TAG}"
  echo "$s"
}

LOG_DIR="logs/train"
mkdir -p "$LOG_DIR"
QUEUE_DIR="$(mktemp -d)"
trap 'rm -rf "$QUEUE_DIR"' EXIT
JOBS="$QUEUE_DIR/jobs"
NEXT="$QUEUE_DIR/next"
LOCK="$QUEUE_DIR/lock"
FAILED="$QUEUE_DIR/failed"
: > "$JOBS"; echo 1 > "$NEXT"; : > "$FAILED"
FINISHED="$QUEUE_DIR/finished"; echo 0 > "$FINISHED"
START_TS=$(date +%s)

# ---- build the job list ------------------------------------------------------
n_skip=0
for DATANAME in $DATANAMES; do
  for SEED in $SEEDS; do
    for MASK in $MASKS; do
      for RATIO in $RATIOS; do
        STEM="$(stem_for "$DATANAME" "$MASK" "$RATIO" "$SEED")"
        if [[ "$SKIP_EXISTING" == "1" && -f "saved_models/${DATANAME}/${STEM}_metadata.json" ]]; then
          n_skip=$((n_skip + 1))
          continue
        fi
        echo "$DATANAME $SEED $MASK $RATIO" >> "$JOBS"
      done
    done
  done
done
n_jobs=$(wc -l < "$JOBS")
echo "jobs to run: ${n_jobs} (skipped, already finished: ${n_skip})"
echo "GPUs: ${GPUS} | workers per GPU: ${JOBS_PER_GPU} | CPU threads per job: ${THREADS_PER_JOB} | scaler=${SCALER} schedule=${NOISE_SCHEDULE} T=${TIMESTEPS}"
for DATANAME in $DATANAMES; do
  set_hparams "$DATANAME"
  echo "  ${DATANAME}: epochs=${H_EPOCHS} bs=${H_BATCH_SIZE} dim=${H_EMBEDDING_DIM} heads=${H_NUM_HEADS}" \
       "depth=${H_ENCODER_DEPTH}/${H_DECODER_DEPTH} dropout=${H_DROPOUT} wd=${H_WEIGHT_DECAY}" \
       "blr=${H_BLR} min_lr=${H_MIN_LR} warmup=${H_WARMUP_EPOCHS} ema=${H_EMA_DECAY}"
done
[[ "$n_jobs" -eq 0 ]] && exit 0

# ---- one worker: take the next job from the queue until it is empty ----------
next_job() {
  # Prints the next job line, or nothing when the queue is exhausted.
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
  # Throughput-based ETA: (elapsed / finished) * remaining. Parallelism is
  # included automatically; early estimates run high because the largest
  # datasets are queued first.
  exec 8> "${LOCK}.done"
  flock 8
  local d now el eta
  d=$(( $(cat "$FINISHED") + 1 ))
  echo "$d" > "$FINISHED"
  flock -u 8
  now=$(date +%s); el=$((now - START_TS))
  eta=$(( el * (n_jobs - d) / d ))
  echo "            progress ${d}/${n_jobs} | elapsed $(fmt_hms "$el") | ETA ~$(fmt_hms "$eta") (finish ~$(date -d "@$((now + eta))" '+%m-%d %H:%M'))"
}

worker() {
  local gpu="$1" slot="$2" line DATANAME SEED MASK RATIO STEM LOG
  while line="$(next_job)"; [[ -n "$line" ]]; do
    read -r DATANAME SEED MASK RATIO <<< "$line"
    STEM="$(stem_for "$DATANAME" "$MASK" "$RATIO" "$SEED")"
    LOG="${LOG_DIR}/${STEM}.log"
    set_hparams "$DATANAME"
    echo "[$(date '+%H:%M:%S')] GPU${gpu}/${slot} START ${STEM} (bs=${H_BATCH_SIZE}, blr=${H_BLR}, epochs=${H_EPOCHS})"
    if python ddpm/train_ddpm.py \
        --dataname "$DATANAME" --gpu "$gpu" \
        --mask_type "$MASK" --ratio "$RATIO" \
        --epochs "$H_EPOCHS" --batch_size "$H_BATCH_SIZE" \
        --timesteps "$TIMESTEPS" --noise_schedule "$NOISE_SCHEDULE" \
        --beta_0 "$BETA_0" --beta_T "$BETA_T" \
        --seed "$SEED" --num_workers "$NUM_WORKERS" --scaler "$SCALER" \
        --embedding_dim "$H_EMBEDDING_DIM" --encoder_depth "$H_ENCODER_DEPTH" \
        --decoder_depth "$H_DECODER_DEPTH" --num_heads "$H_NUM_HEADS" \
        --decoder_num_heads "$H_DECODER_NUM_HEADS" --mlp_ratio "$MLP_RATIO" \
        --dropout "$H_DROPOUT" --accum_iter "$ACCUM_ITER" \
        --blr "$H_BLR" --min_lr "$H_MIN_LR" --warmup_epochs "$H_WARMUP_EPOCHS" \
        --weight_decay "$H_WEIGHT_DECAY" --beta1 "$BETA1" --beta2 "$BETA2" \
        --ema_decay "$H_EMA_DECAY" \
        --save_interval "$SAVE_INTERVAL" --save_name "${STEM}.pt" \
        > "$LOG" 2>&1; then
      echo "[$(date '+%H:%M:%S')] GPU${gpu}/${slot} DONE  ${STEM}"
      report_progress
    else
      echo "[$(date '+%H:%M:%S')] GPU${gpu}/${slot} FAIL  ${STEM} (see ${LOG})"
      echo "$STEM" >> "$FAILED"
      report_progress
    fi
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
echo "All ${n_jobs} training runs completed in $(fmt_hms $(( $(date +%s) - START_TS )))."