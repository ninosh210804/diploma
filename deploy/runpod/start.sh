#!/usr/bin/env bash
# SummyAI GPU worker on a RunPod pod (or any Linux box with an NVIDIA GPU and CUDA 12.8+ driver).
#
#   bash /workspace/diploma/deploy/runpod/start.sh
#
# Run it after every pod start. It is safe to re-run: slow steps are skipped when nothing changed.
#   1. installs ffmpeg (the container disk is wiped when a pod stops; /workspace survives)
#   2. creates a Python 3.12 venv on /workspace and installs the backend + ML requirements (only when they change)
#   3. applies database migrations and seeds the admin / demo accounts
#   4. downloads every model into /workspace/models once (~20 GB on the first start)
#   5. starts the Celery worker in the background (log: /workspace/worker.log)
#
# The worker only makes outgoing connections (Neon, Upstash, R2, Hugging Face), so the pod needs no open ports.
set -euo pipefail

WS="${WORKSPACE_DIR:-/workspace}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="${SUMMYAI_ENV:-$WS/summyai.env}"
VENV="$WS/venv-summyai"
LOG="$WS/worker.log"
PIDFILE="$WS/worker.pid"

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

if [ ! -f "$ENV_FILE" ]; then
  echo "Missing $ENV_FILE. Create it from the template and fill in the values:"
  echo "  cp $REPO/deploy/runpod/summyai.env.example $ENV_FILE && nano $ENV_FILE"
  exit 1
fi
set -a
# shellcheck disable=SC1090
. "$ENV_FILE"
set +a

# pod defaults (the env file can override them)
export PIPELINE_IMPL="${PIPELINE_IMPL:-real}"
export PIPELINE_DEVICE="${PIPELINE_DEVICE:-cuda}"
export MODEL_DIR="${MODEL_DIR:-$WS/models}"
export HF_HOME="${HF_HOME:-$MODEL_DIR/hf}"
export BROKER_POLLING_INTERVAL="${BROKER_POLLING_INTERVAL:-30}"
export DB_CONNECT_TIMEOUT="${DB_CONNECT_TIMEOUT:-15}"
export PYTHONUNBUFFERED=1

say "GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || {
  echo "nvidia-smi failed: this pod has no usable GPU"; exit 1; }

say "System packages"
if ! command -v ffmpeg >/dev/null 2>&1; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg >/dev/null
fi
ffmpeg -version | head -1

say "Python environment ($VENV)"
command -v uv >/dev/null 2>&1 || pip install -q uv
REQ_HASH="$(cat "$REPO/backend/requirements.txt" "$REPO/backend/requirements-ml.txt" | sha256sum | cut -c1-16)"
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.12 "$VENV"
fi
if [ ! -f "$VENV/.req-$REQ_HASH" ]; then
  echo "installing requirements (first time: several minutes, torch + whisperx are big)"
  VIRTUAL_ENV="$VENV" uv pip install -r "$REPO/backend/requirements.txt" -r "$REPO/backend/requirements-ml.txt"
  rm -f "$VENV"/.req-*
  touch "$VENV/.req-$REQ_HASH"
else
  echo "requirements unchanged, skipping install"
fi
# shellcheck disable=SC1091
. "$VENV/bin/activate"
# faster-whisper (CTranslate2) loads cuDNN / cuBLAS from the NVIDIA wheels installed with torch
SITE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export LD_LIBRARY_PATH="$SITE/nvidia/cudnn/lib:$SITE/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"

cd "$REPO/backend"

say "Database migrations"
alembic upgrade head

if [ "${SEED_ON_START:-true}" = "true" ]; then
  say "Seed (admin + demo accounts, idempotent)"
  python -m scripts.seed || echo "WARNING: seed failed, continuing (the worker does not need it)"
fi

say "Models ($MODEL_DIR)"
mkdir -p "$MODEL_DIR"
MODEL_HASH="$({ env | grep -E '^(WHISPER_MODEL|DIARIZE|DIARIZE_MODEL|ALIGN_MODEL_..|MODEL_REPO_ID(_..)?|SUMMARIZER_MODEL)=' || true; } | sort | sha256sum | cut -c1-16)"
if [ ! -f "$MODEL_DIR/.prefetched-$MODEL_HASH" ]; then
  echo "downloading and test-loading every model (first time: 10-20 min)"
  python -m pipeline.real prefetch
  rm -f "$MODEL_DIR"/.prefetched-*
  touch "$MODEL_DIR/.prefetched-$MODEL_HASH"
else
  echo "models already downloaded for this configuration"
fi

say "Worker"
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "stopping the running worker ($(cat "$PIDFILE"))"
  kill -TERM "$(cat "$PIDFILE")" || true
  for _ in $(seq 1 30); do kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break; sleep 1; done
fi
# --concurrency 1: one job at a time on the GPU. -B: embedded beat (orphan recovery, daily subscription expiry).
# gossip / mingle / heartbeat only matter with several workers and cost Redis commands, which Upstash bills.
nohup celery -A worker.celery_app worker --loglevel=INFO --concurrency=1 \
  -B -s "$WS/celerybeat-schedule" --without-gossip --without-mingle --without-heartbeat \
  >>"$LOG" 2>&1 &
echo $! >"$PIDFILE"
sleep 5
if kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "worker running (pid $(cat "$PIDFILE")). Follow it with:  tail -f $LOG"
else
  echo "worker exited, last log lines:"; tail -30 "$LOG"; exit 1
fi
