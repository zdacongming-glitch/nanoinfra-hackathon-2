#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

RUN_NAME="${RUN_NAME:-a1_mqa_d6_lr3e4_s42_steps2750}"
OUT_DIR="${OUT_DIR:-outputs/h2/${RUN_NAME}}"
MAX_STEPS="${MAX_STEPS:-2750}"
FINAL_STEP="$((MAX_STEPS - 1))"

if ! grep -Fq "template=['text_tokens']" modalities/text/data_source.py; then
  echo "ERROR: A1 requires the text-only recipe in modalities/text/data_source.py." >&2
  exit 2
fi

GPU_COUNT="$(nvidia-smi -L | wc -l)"
if [[ "${GPU_COUNT}" -lt 2 ]]; then
  echo "ERROR: A1 requires two visible GPUs; found ${GPU_COUNT}." >&2
  exit 2
fi

if [[ -e "${OUT_DIR}/train.log" ]]; then
  echo "ERROR: ${OUT_DIR}/train.log already exists; refusing to overwrite it." >&2
  exit 2
fi

mkdir -p "${OUT_DIR}"

git rev-parse HEAD > "${OUT_DIR}/git_commit.txt"
git status --short > "${OUT_DIR}/git_status.txt"
git diff > "${OUT_DIR}/source.diff"
nvidia-smi > "${OUT_DIR}/hardware.txt"

{
  echo "experiment=A1_standard_MQA"
  echo "run_name=${RUN_NAME}"
  echo "model.depth=6"
  echo "model.dim=384"
  echo "model.n_head=3"
  echo "model.n_kv_head=1"
  echo "max_steps=${MAX_STEPS}"
  echo "sequence_len=512"
  echo "device_batch_size=16"
  echo "total_batch_size=131072"
  echo "seed=42"
  echo "optimizer.lr_max=3e-4"
  echo "optimizer.scheduler.warmup_steps=0"
  echo "optimizer.scheduler.warmdown_ratio=0.2"
  echo "evaluation.text.eval_at=[${FINAL_STEP}]"
  echo "evaluation.text.eval_tokens=1048576"
  echo "checkpoint.enabled=false"
  echo "use_compile=true"
} > "${OUT_DIR}/run_config.txt"

SECONDS=0
set +e
CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --standalone \
  --nproc_per_node=2 \
  -m modalities.text.train_text \
  model.depth=6 \
  model.dim=384 \
  model.n_head=3 \
  model.n_kv_head=1 \
  max_steps="${MAX_STEPS}" \
  sequence_len=512 \
  device_batch_size=16 \
  total_batch_size=131072 \
  seed=42 \
  optimizer.lr_max=3e-4 \
  optimizer.scheduler.warmup_steps=0 \
  optimizer.scheduler.warmdown_ratio=0.2 \
  use_compile=true \
  checkpoint.enabled=false \
  "evaluation.text.eval_at=[${FINAL_STEP}]" \
  evaluation.text.eval_tokens=1048576 \
  wandb.enabled=false \
  logging.log_every=25 \
  2>&1 | tee "${OUT_DIR}/train.log"
STATUS="${PIPESTATUS[0]}"
set -e

WALL_SECONDS="${SECONDS}"
{
  echo "WALL_SECONDS=${WALL_SECONDS}"
  echo "EXIT_STATUS=${STATUS}"
} | tee "${OUT_DIR}/time.txt"

exit "${STATUS}"
