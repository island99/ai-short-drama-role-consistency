#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MODE="${1:-eval}"
DEFAULT_MODEL_DIR="${DEFAULT_MODEL_DIR:-saves/hongloumeng/qwen35_9b_full_sft}"
MODEL_PATH="${MODEL_PATH:-}"
DATASET="${DATASET:-hongloumeng_sft_val}"
EVAL_DATASET="${EVAL_DATASET:-${DATASET}}"
DATASET_DIR="${DATASET_DIR:-data/llamafactory/hongloumeng_sft}"
TEMPLATE="${TEMPLATE:-qwen}"
CUTOFF_LEN="${CUTOFF_LEN:-4096}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29501}"
OUT_DIR="${OUT_DIR:-saves/hongloumeng/eval_$(date +%Y%m%d_%H%M%S)}"
RUNTIME_YAML="${RUNTIME_YAML:-/tmp/hongloumeng_sft_eval.yaml}"
PROMPTS_FILE="${PROMPTS_FILE:-/tmp/hongloumeng_eval_prompts.txt}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
PRINT_SAMPLES="${PRINT_SAMPLES:-3}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"

export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export REPORT_TO="${REPORT_TO:-none}"
export FORCE_TORCHRUN=1
export NPROC_PER_NODE
export MASTER_PORT

usage() {
  cat <<'USAGE'
Usage:
  scripts/evaluate_sft.sh eval     # run LLaMA-Factory eval_loss on val/test data
  scripts/evaluate_sft.sh sample   # generate answers for several Hongloumeng prompts

Important env vars:
  MODEL_PATH       Fine-tuned model/checkpoint path.
                   Default: newest complete checkpoint under DEFAULT_MODEL_DIR,
                   or DEFAULT_MODEL_DIR when it is already a complete model.
  DEFAULT_MODEL_DIR
                   Training output directory.
                   Default: saves/hongloumeng/qwen35_9b_full_sft
  DATASET          LLaMA-Factory dataset name.
                   Default: hongloumeng_sft_val
  EVAL_DATASET     LLaMA-Factory eval dataset name.
                   Default: DATASET
  DATASET_DIR      Dataset directory.
                   Default: data/llamafactory/hongloumeng_sft
  NPROC_PER_NODE   GPU processes for eval.
                   Default: 1
  PROMPTS_FILE     Prompt file for sample mode. One prompt per line.
  PRINT_SAMPLES    Number of GT/prediction samples printed after eval.
                   Default: 3. Set 0 to disable.
  SAMPLE_SEED      Seed for selecting eval comparison samples.
                   Default: 42

Examples:
  MODEL_PATH=saves/hongloumeng/qwen35_9b_full_sft/checkpoint-100 scripts/evaluate_sft.sh eval
  DATASET=hongloumeng_sft_test scripts/evaluate_sft.sh eval
  MODEL_PATH=saves/hongloumeng/qwen35_9b_full_sft scripts/evaluate_sft.sh sample
USAGE
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing command: $1" >&2
    exit 1
  }
}

resolve_model_path() {
  local candidate="${MODEL_PATH:-${DEFAULT_MODEL_DIR}}"
  local latest_checkpoint=""

  if [[ -d "${candidate}" ]]; then
    latest_checkpoint="$(find "${candidate}" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -1)"
  fi

  if [[ -z "${MODEL_PATH}" ]]; then
    if has_model_files "${DEFAULT_MODEL_DIR}"; then
      MODEL_PATH="${DEFAULT_MODEL_DIR}"
    elif [[ -n "${latest_checkpoint}" ]] && has_model_files "${latest_checkpoint}"; then
      MODEL_PATH="${latest_checkpoint}"
      echo "Using latest checkpoint: ${MODEL_PATH}"
    else
      MODEL_PATH="${DEFAULT_MODEL_DIR}"
    fi
  elif [[ -d "${MODEL_PATH}" ]] && ! has_model_files "${MODEL_PATH}" && [[ -n "${latest_checkpoint}" ]] && has_model_files "${latest_checkpoint}"; then
    echo "MODEL_PATH is an output directory without complete model files; using latest checkpoint: ${latest_checkpoint}"
    MODEL_PATH="${latest_checkpoint}"
  fi

  if [[ ! -e "${MODEL_PATH}" ]]; then
    echo "MODEL_PATH does not exist: ${MODEL_PATH}" >&2
    echo "Available checkpoints:" >&2
    find saves -maxdepth 4 -type d -name 'checkpoint-*' 2>/dev/null | sort >&2 || true
    exit 1
  fi

  if ! has_model_files "${MODEL_PATH}"; then
    echo "MODEL_PATH exists but does not look like a loadable Hugging Face model: ${MODEL_PATH}" >&2
    echo "Expected config.json plus model weights in the directory." >&2
    echo "Available checkpoints:" >&2
    find saves -maxdepth 4 -type d -name 'checkpoint-*' 2>/dev/null | sort >&2 || true
    exit 1
  fi
}

has_model_files() {
  local path="$1"
  [[ -f "${path}/config.json" ]] || return 1
  compgen -G "${path}/*.safetensors" >/dev/null && return 0
  compgen -G "${path}/*.bin" >/dev/null && return 0
  [[ -f "${path}/model.safetensors.index.json" ]] && return 0
  [[ -f "${path}/pytorch_model.bin.index.json" ]] && return 0
  return 1
}

write_eval_yaml() {
  python - <<'PY'
import os
from pathlib import Path

runtime = Path(os.environ["RUNTIME_YAML"])
text = f"""### model
model_name_or_path: {os.environ['MODEL_PATH']}
trust_remote_code: true

### method
stage: sft
do_train: false
finetuning_type: full

### dataset
dataset_dir: {os.environ['DATASET_DIR']}
dataset: {os.environ['DATASET']}
eval_dataset: {os.environ['EVAL_DATASET']}
template: {os.environ['TEMPLATE']}
cutoff_len: {os.environ['CUTOFF_LEN']}
overwrite_cache: true
preprocessing_num_workers: 16
val_size: 0.0

### output
output_dir: {os.environ['OUT_DIR']}
logging_steps: 5
overwrite_output_dir: true
report_to: none

### eval
do_eval: true
per_device_eval_batch_size: 1
predict_with_generate: false
bf16: true
"""
runtime.write_text(text, encoding="utf-8")
print(runtime)
PY
}

run_eval() {
  require_cmd llamafactory-cli
  resolve_model_path
  mkdir -p "${OUT_DIR}"
  export MODEL_PATH DATASET EVAL_DATASET DATASET_DIR TEMPLATE CUTOFF_LEN OUT_DIR RUNTIME_YAML
  write_eval_yaml
  echo "Model: ${MODEL_PATH}"
  echo "Dataset: ${DATASET}"
  echo "Eval dataset: ${EVAL_DATASET}"
  echo "Eval config: ${RUNTIME_YAML}"
  echo "Logs: ${OUT_DIR}"
  llamafactory-cli train "${RUNTIME_YAML}" 2>&1 | tee "${OUT_DIR}/eval.log"
  echo
  echo "Key metrics:"
  grep -E "eval_loss|perplexity|eval_runtime|eval_samples_per_second" "${OUT_DIR}/eval.log" || true
  if [[ "${PRINT_SAMPLES}" != "0" ]]; then
    print_eval_samples 2>&1 | tee "${OUT_DIR}/samples.log"
  fi
}

print_eval_samples() {
  resolve_model_path
  export MODEL_PATH DATASET_DIR EVAL_DATASET MAX_NEW_TOKENS PRINT_SAMPLES SAMPLE_SEED
  python - <<'PY'
import json
import os
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = os.environ["MODEL_PATH"]
dataset_dir = Path(os.environ["DATASET_DIR"])
eval_dataset = os.environ["EVAL_DATASET"]
max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "256"))
sample_count = int(os.environ.get("PRINT_SAMPLES", "3"))
seed = int(os.environ.get("SAMPLE_SEED", "42"))


def dataset_file() -> Path:
    info_path = dataset_dir / "dataset_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        file_name = info.get(eval_dataset, {}).get("file_name")
        if file_name:
            return dataset_dir / file_name
    return dataset_dir / f"{eval_dataset}.json"


def build_prompt(row: dict) -> str:
    instruction = (row.get("instruction") or "").strip()
    query = (row.get("input") or "").strip()
    return f"{instruction}\n\n{query}".strip()


data_path = dataset_file()
if not data_path.exists():
    raise SystemExit(f"eval dataset file not found: {data_path}")

data = json.loads(data_path.read_text(encoding="utf-8"))
if not data:
    raise SystemExit(f"eval dataset is empty: {data_path}")

random.seed(seed)
rows = random.sample(data, min(sample_count, len(data)))

print("\nGT / Prediction samples")
print(f"Dataset file: {data_path}")
print(f"Sample count: {len(rows)}")
print(f"Model: {model_path}")

tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()

for idx, row in enumerate(rows, 1):
    prompt = build_prompt(row)
    gt = (row.get("output") or "").strip()
    system = (row.get("system") or "").strip()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    if hasattr(tok, "apply_chat_template"):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = (system + "\n\n" if system else "") + prompt

    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
        )
    pred = tok.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

    print("\n" + "=" * 100)
    print(f"Sample {idx}")
    print("-" * 100)
    print("PROMPT:")
    print(prompt)
    print("-" * 100)
    print("GT:")
    print(gt)
    print("-" * 100)
    print("PRED:")
    print(pred)
PY
}

write_default_prompts() {
  if [[ ! -f "${PROMPTS_FILE}" ]]; then
    cat > "${PROMPTS_FILE}" <<'EOF_PROMPTS'
请你以林黛玉的口吻，评价宝玉摔玉这件事。
请你以薛宝钗的口吻，劝慰一个心事重重的人。
请判断下面这段话更像红楼梦中的哪位人物，并说明理由：我不过是白嘱咐一句，你们倒都认真起来了。
请以王熙凤的语气，写一段短短的管家训话。
EOF_PROMPTS
  fi
}

run_sample() {
  resolve_model_path
  write_default_prompts
  export MODEL_PATH PROMPTS_FILE MAX_NEW_TOKENS
  python - <<'PY'
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = os.environ["MODEL_PATH"]
prompts_file = os.environ["PROMPTS_FILE"]
max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "256"))

print(f"Loading model: {model_path}")
tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()

with open(prompts_file, encoding="utf-8") as f:
    prompts = [line.strip() for line in f if line.strip()]

for i, prompt in enumerate(prompts, 1):
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tok, "apply_chat_template"):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.05,
        )
    gen = tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    print("\n" + "=" * 80)
    print(f"Prompt {i}: {prompt}")
    print("-" * 80)
    print(gen.strip())
PY
}

case "${MODE}" in
  eval) run_eval ;;
  sample) run_sample ;;
  -h|--help|help) usage ;;
  *)
    echo "Unknown mode: ${MODE}" >&2
    usage
    exit 2
    ;;
esac
