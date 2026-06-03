#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -z "${MODEL_NAME_OR_PATH:-}" ]]; then
  echo "MODEL_NAME_OR_PATH is required. Point it to the SFT model/checkpoint." >&2
  exit 1
fi

RUN_STARTED_AT="$(date '+%Y-%m-%d %H:%M:%S %Z')"
RUN_ID="${RUN_ID:-$(date '+%Y%m%d_%H%M%S')}"
RUN_NAME="${RUN_NAME:-hongloumeng-full-dpo-${RUN_ID}}"
REF_MODEL_NAME_OR_PATH="${REF_MODEL_NAME_OR_PATH:-${MODEL_NAME_OR_PATH}}"
OUTPUT_DIR="${OUTPUT_DIR:-saves/hongloumeng/qwen35_9b_full_dpo}"
LOG_DIR="${LOG_DIR:-logs/dpo_${RUN_ID}}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/train.log}"

NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29510}"
TRAIN_FLASH_ATTN="${TRAIN_FLASH_ATTN:-disabled}"
LOGGING_STEPS="${LOGGING_STEPS:-5}"
EVAL_STEPS="${EVAL_STEPS:-25}"
SAVE_STEPS="${SAVE_STEPS:-${EVAL_STEPS}}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"
REPORT_TO="${REPORT_TO:-wandb}"
LEARNING_RATE="${LEARNING_RATE:-5.0e-6}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1.0}"
PREF_BETA="${PREF_BETA:-0.1}"
PREF_FTX="${PREF_FTX:-0.05}"
CONFIG_TEMPLATE="training/llamafactory/qwen35_9b_full_dpo_b200.yaml"
CONFIG_RUNTIME="${CONFIG_RUNTIME:-/tmp/hongloumeng_qwen35_9b_full_dpo_b200.yaml}"

export WANDB_PROJECT="${WANDB_PROJECT:-llamafactory}"
export WANDB_NAME="${WANDB_NAME:-${RUN_NAME}}"
export WANDB_DIR="${WANDB_DIR:-${ROOT_DIR}/wandb}"

if [[ "${WANDB_DISABLED:-false}" == "true" || "${WANDB_MODE:-}" == "disabled" ]]; then
  REPORT_TO="none"
fi

if [[ ! -f "data/llamafactory/hongloumeng_dpo/dataset_info.json" ]]; then
  echo "DPO dataset is missing. Run: python3 scripts/export_dpo.py" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}" "$(dirname "${CONFIG_RUNTIME}")"

export MODEL_NAME_OR_PATH REF_MODEL_NAME_OR_PATH OUTPUT_DIR TRAIN_FLASH_ATTN LOGGING_STEPS SAVE_STEPS SAVE_TOTAL_LIMIT
export EVAL_STEPS REPORT_TO RUN_NAME CONFIG_RUNTIME LEARNING_RATE NUM_TRAIN_EPOCHS PREF_BETA PREF_FTX
python - <<'PY'
import os
from pathlib import Path

template = Path("training/llamafactory/qwen35_9b_full_dpo_b200.yaml")
runtime = Path(os.environ["CONFIG_RUNTIME"])
text = template.read_text(encoding="utf-8")
for key in [
    "MODEL_NAME_OR_PATH",
    "REF_MODEL_NAME_OR_PATH",
    "OUTPUT_DIR",
    "TRAIN_FLASH_ATTN",
    "LOGGING_STEPS",
    "SAVE_STEPS",
    "SAVE_TOTAL_LIMIT",
    "EVAL_STEPS",
    "REPORT_TO",
    "RUN_NAME",
    "LEARNING_RATE",
    "NUM_TRAIN_EPOCHS",
    "PREF_BETA",
    "PREF_FTX",
]:
    text = text.replace("${" + key + "}", os.environ[key])
runtime.write_text(text, encoding="utf-8")
PY

cp "${CONFIG_RUNTIME}" "${LOG_DIR}/train_config.yaml"

exec > >(tee -a "${LOG_FILE}") 2>&1

export FORCE_TORCHRUN=1
export NNODES NPROC_PER_NODE MASTER_ADDR MASTER_PORT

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
echo "Hongloumeng full-parameter DPO training run"
echo "============================================================"
echo "started_at: ${RUN_STARTED_AT}"
echo "run_id: ${RUN_ID}"
echo "run_name: ${RUN_NAME}"
echo "root_dir: ${ROOT_DIR}"
echo "hostname: $(hostname)"
echo "user: $(whoami)"
echo "git_commit: $(git rev-parse --short HEAD 2>/dev/null || echo '<unknown>')"
echo "model_name_or_path: ${MODEL_NAME_OR_PATH}"
echo "ref_model_name_or_path: ${REF_MODEL_NAME_OR_PATH}"
echo "output_dir: ${OUTPUT_DIR}"
echo "log_dir: ${LOG_DIR}"
echo "log_file: ${LOG_FILE}"
echo "config_runtime: ${CONFIG_RUNTIME}"
echo "nproc_per_node: ${NPROC_PER_NODE}"
echo "learning_rate: ${LEARNING_RATE}"
echo "num_train_epochs: ${NUM_TRAIN_EPOCHS}"
echo "pref_beta: ${PREF_BETA}"
echo "pref_ftx: ${PREF_FTX}"
echo "logging_steps: ${LOGGING_STEPS}"
echo "save_steps: ${SAVE_STEPS}"
echo "eval_steps: ${EVAL_STEPS}"
echo "report_to: ${REPORT_TO}"
echo "wandb_project: ${WANDB_PROJECT}"
echo "wandb_entity: ${WANDB_ENTITY:-<unset>}"
echo "wandb_name: ${WANDB_NAME}"
echo "wandb_mode: ${WANDB_MODE:-online}"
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
PY
echo "runtime_config:"
sed 's/^/  /' "${CONFIG_RUNTIME}"
echo "============================================================"
echo "Launching DPO training..."
echo "============================================================"

llamafactory-cli train "${CONFIG_RUNTIME}"

echo "============================================================"
echo "DPO training finished"
echo "finished_at: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "output_dir: ${OUTPUT_DIR}"
echo "log_file: ${LOG_FILE}"
echo "============================================================"
