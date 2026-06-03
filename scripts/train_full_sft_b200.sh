#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -z "${MODEL_NAME_OR_PATH:-}" ]]; then
  echo "MODEL_NAME_OR_PATH is required, e.g. /path/to/Qwen3.5-9B-Instruct" >&2
  exit 1
fi

RUN_STARTED_AT="$(date '+%Y-%m-%d %H:%M:%S %Z')"
RUN_ID="${RUN_ID:-$(date '+%Y%m%d_%H%M%S')}"
RUN_NAME="${RUN_NAME:-hongloumeng-sft-${RUN_ID}}"
OUTPUT_DIR="${OUTPUT_DIR:-saves/hongloumeng/qwen35_9b_full_sft}"
LOG_DIR="${LOG_DIR:-logs/train_${RUN_ID}}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/train.log}"

NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
TRAIN_FLASH_ATTN="${TRAIN_FLASH_ATTN:-disabled}"
LOGGING_STEPS="${LOGGING_STEPS:-5}"
EVAL_STEPS="${EVAL_STEPS:-25}"
SAVE_STEPS="${SAVE_STEPS:-${EVAL_STEPS}}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"
REPORT_TO="${REPORT_TO:-wandb}"
CONFIG_TEMPLATE="training/llamafactory/qwen35_9b_full_sft_b200.yaml"
CONFIG_RUNTIME="${CONFIG_RUNTIME:-/tmp/hongloumeng_qwen35_9b_full_sft_b200.yaml}"

export WANDB_PROJECT="${WANDB_PROJECT:-llamafactory}"
export WANDB_NAME="${WANDB_NAME:-${RUN_NAME}}"
export WANDB_DIR="${WANDB_DIR:-${ROOT_DIR}/wandb}"

if [[ "${WANDB_DISABLED:-false}" == "true" || "${WANDB_MODE:-}" == "disabled" ]]; then
  REPORT_TO="none"
fi

mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}" "$(dirname "${CONFIG_RUNTIME}")"

export MODEL_NAME_OR_PATH OUTPUT_DIR TRAIN_FLASH_ATTN LOGGING_STEPS SAVE_STEPS SAVE_TOTAL_LIMIT EVAL_STEPS REPORT_TO RUN_NAME CONFIG_RUNTIME
python - <<'PY'
import os
from pathlib import Path

template = Path("training/llamafactory/qwen35_9b_full_sft_b200.yaml")
runtime = Path(os.environ["CONFIG_RUNTIME"])
text = template.read_text(encoding="utf-8")
for key in [
    "MODEL_NAME_OR_PATH",
    "OUTPUT_DIR",
    "TRAIN_FLASH_ATTN",
    "LOGGING_STEPS",
    "SAVE_STEPS",
    "SAVE_TOTAL_LIMIT",
    "EVAL_STEPS",
    "REPORT_TO",
    "RUN_NAME",
]:
    text = text.replace("${" + key + "}", os.environ[key])
runtime.write_text(text, encoding="utf-8")
PY

cp "${CONFIG_RUNTIME}" "${LOG_DIR}/train_config.yaml"

exec > >(tee -a "${LOG_FILE}") 2>&1

export FORCE_TORCHRUN=1
export NNODES
export NPROC_PER_NODE
export MASTER_ADDR
export MASTER_PORT

mask_secret() {
  local value="${1:-}"
  if [[ -z "${value}" ]]; then
    echo "<unset>"
  elif [[ "${#value}" -le 12 ]]; then
    echo "***"
  else
    echo "${value:0:8}...${value: -4}"
  fi
}

echo "============================================================"
echo "Hongloumeng SFT training run"
echo "============================================================"
echo "started_at: ${RUN_STARTED_AT}"
echo "run_id: ${RUN_ID}"
echo "run_name: ${RUN_NAME}"
echo "root_dir: ${ROOT_DIR}"
echo "hostname: $(hostname)"
echo "user: $(whoami)"
echo "git_commit: $(git rev-parse --short HEAD 2>/dev/null || echo '<unknown>')"
echo "model_name_or_path: ${MODEL_NAME_OR_PATH}"
echo "output_dir: ${OUTPUT_DIR}"
echo "log_dir: ${LOG_DIR}"
echo "log_file: ${LOG_FILE}"
echo "config_template: ${CONFIG_TEMPLATE}"
echo "config_runtime: ${CONFIG_RUNTIME}"
echo "nproc_per_node: ${NPROC_PER_NODE}"
echo "nnodes: ${NNODES}"
echo "master_addr: ${MASTER_ADDR}"
echo "master_port: ${MASTER_PORT}"
echo "logging_steps: ${LOGGING_STEPS}"
echo "save_steps: ${SAVE_STEPS}"
echo "save_total_limit: ${SAVE_TOTAL_LIMIT}"
echo "eval_steps: ${EVAL_STEPS}"
echo "train_flash_attn: ${TRAIN_FLASH_ATTN}"
echo "report_to: ${REPORT_TO}"
echo "wandb_project: ${WANDB_PROJECT}"
echo "wandb_entity: ${WANDB_ENTITY:-<unset>}"
echo "wandb_name: ${WANDB_NAME}"
echo "wandb_mode: ${WANDB_MODE:-online}"
echo "wandb_dir: ${WANDB_DIR}"
echo "wandb_api_key: $(mask_secret "${WANDB_API_KEY:-}")"
echo "python: $(which python) $(python -V 2>&1)"
echo "llamafactory_cli: $(command -v llamafactory-cli || echo '<missing>')"
python - <<'PY'
import importlib.metadata as m
for pkg in ["torch", "transformers", "datasets", "accelerate", "peft", "trl", "deepspeed", "llamafactory"]:
    try:
        print(f"{pkg}: {m.version(pkg)}")
    except Exception:
        print(f"{pkg}: <missing>")
try:
    import torch
    print(f"torch_cuda_available: {torch.cuda.is_available()}")
    print(f"torch_cuda_version: {torch.version.cuda}")
    print(f"torch_gpu_count: {torch.cuda.device_count()}")
except Exception as exc:
    print(f"torch_inspect_error: {exc!r}")
PY
echo "gpu_summary:"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader,nounits 2>/dev/null || true
echo "runtime_config:"
sed 's/^/  /' "${CONFIG_RUNTIME}"
echo "============================================================"
echo "Launching training..."
echo "============================================================"

llamafactory-cli train "${CONFIG_RUNTIME}"

echo "============================================================"
echo "Training finished"
echo "finished_at: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "output_dir: ${OUTPUT_DIR}"
echo "log_file: ${LOG_FILE}"
echo "============================================================"
