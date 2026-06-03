#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv-lf}"
USE_EXISTING_ENV="${USE_EXISTING_ENV:-1}"
PYTHON_CMD="${PYTHON_CMD:-python}"

TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
TORCH_PACKAGES="${TORCH_PACKAGES:-torch torchvision torchaudio}"

LLAMAFACTORY_DIR="${LLAMAFACTORY_DIR:-third_party/LLaMA-Factory}"
LLAMAFACTORY_REPO="${LLAMAFACTORY_REPO:-https://github.com/hiyouga/LLaMA-Factory.git}"
LLAMAFACTORY_REF="${LLAMAFACTORY_REF:-main}"
LLAMAFACTORY_EXTRAS="${LLAMAFACTORY_EXTRAS:-}"
LLAMAFACTORY_INSTALL_MODE="${LLAMAFACTORY_INSTALL_MODE:-auto}" # auto | git | pip | local
LLAMAFACTORY_PIP_PACKAGE="${LLAMAFACTORY_PIP_PACKAGE:-llamafactory}"

INSTALL_TORCH="${INSTALL_TORCH:-0}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-0}"
INSTALL_DEEPSPEED="${INSTALL_DEEPSPEED:-1}"
INSTALL_MISSING_CORE="${INSTALL_MISSING_CORE:-1}"
EXPORT_SFT_DATA="${EXPORT_SFT_DATA:-1}"
FAIL_ON_MISSING_SFT_INPUT="${FAIL_ON_MISSING_SFT_INPUT:-0}"

SFT_INPUT_DIR="${SFT_INPUT_DIR:-data/processed/hongloumeng_four_llm_local}"
SFT_OUT_DIR="${SFT_OUT_DIR:-data/llamafactory/hongloumeng_sft}"

require_python() {
  "${PYTHON_CMD}" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Python >= 3.10 is recommended for LLaMA-Factory training, got {sys.version.split()[0]}")
PY
}

prepare_python_env() {
  if [[ "${USE_EXISTING_ENV}" == "1" ]]; then
    PYTHON_CMD="${PYTHON_BIN:-python}"
    local python_executable
    python_executable="$("${PYTHON_CMD}" -c 'import sys; print(sys.executable)')"
    PATH="$(dirname "${python_executable}"):${PATH}"
    export PATH
    echo "Using existing Python environment: ${python_executable}"
  else
    if [[ ! -d "${VENV_DIR}" ]]; then
      "${PYTHON_BIN}" -m venv "${VENV_DIR}"
    fi
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
    PYTHON_CMD="python"
  fi
  "${PYTHON_CMD}" -m pip install --upgrade pip setuptools wheel packaging ninja
}

install_torch() {
  if [[ "${INSTALL_TORCH}" == "1" ]]; then
    "${PYTHON_CMD}" -m pip install --upgrade ${TORCH_PACKAGES} --index-url "${TORCH_INDEX_URL}"
  fi
}

install_missing_core() {
  if [[ "${INSTALL_MISSING_CORE}" == "1" ]]; then
    local missing
    missing="$("${PYTHON_CMD}" - <<'PY'
import importlib.util
modules = [("accelerate", "accelerate"), ("peft", "peft"), ("trl", "trl")]
print(" ".join(pkg for mod, pkg in modules if importlib.util.find_spec(mod) is None))
PY
)"
    if [[ -n "${missing}" ]]; then
      echo "Installing missing core packages: ${missing}"
      "${PYTHON_CMD}" -m pip install ${missing}
    else
      echo "Core packages already available: accelerate peft trl"
    fi
  fi
}

install_llamafactory() {
  if command -v llamafactory-cli >/dev/null 2>&1; then
    echo "LLaMA-Factory already available: $(command -v llamafactory-cli)"
    return
  fi

  if [[ "${LLAMAFACTORY_INSTALL_MODE}" == "local" ]]; then
    install_llamafactory_from_local
    return
  fi

  if [[ "${LLAMAFACTORY_INSTALL_MODE}" == "pip" ]]; then
    install_llamafactory_from_pip
    return
  fi

  if [[ "${LLAMAFACTORY_INSTALL_MODE}" == "git" ]]; then
    install_llamafactory_from_git
    return
  fi

  if ! install_llamafactory_from_git; then
    echo "Git install failed, falling back to pip package: ${LLAMAFACTORY_PIP_PACKAGE}" >&2
    install_llamafactory_from_pip
  fi
}

install_llamafactory_from_local() {
  if [[ ! -d "${LLAMAFACTORY_DIR}" ]]; then
    echo "LLAMAFACTORY_DIR does not exist: ${LLAMAFACTORY_DIR}" >&2
    exit 1
  fi
  "${PYTHON_CMD}" -m pip install -e "${LLAMAFACTORY_DIR}${LLAMAFACTORY_EXTRAS}"
}

install_llamafactory_from_git() {
  mkdir -p "$(dirname "${LLAMAFACTORY_DIR}")"
  if [[ ! -d "${LLAMAFACTORY_DIR}/.git" ]]; then
    git clone "${LLAMAFACTORY_REPO}" "${LLAMAFACTORY_DIR}" || return 1
  fi
  git -C "${LLAMAFACTORY_DIR}" fetch --all --tags || return 1
  git -C "${LLAMAFACTORY_DIR}" checkout "${LLAMAFACTORY_REF}" || return 1
  "${PYTHON_CMD}" -m pip install -e "${LLAMAFACTORY_DIR}${LLAMAFACTORY_EXTRAS}"
}

install_llamafactory_from_pip() {
  "${PYTHON_CMD}" -m pip install --upgrade "${LLAMAFACTORY_PIP_PACKAGE}${LLAMAFACTORY_EXTRAS}"
}

install_training_accelerators() {
  if [[ "${INSTALL_DEEPSPEED}" == "1" ]]; then
    DS_BUILD_OPS="${DS_BUILD_OPS:-0}" "${PYTHON_CMD}" -m pip install --upgrade deepspeed
  fi
  if [[ "${INSTALL_FLASH_ATTN}" == "1" ]]; then
    FLASH_ATTENTION_SKIP_CUDA_BUILD="${FLASH_ATTENTION_SKIP_CUDA_BUILD:-FALSE}" \
      "${PYTHON_CMD}" -m pip install --upgrade flash-attn --no-build-isolation
  fi
}

export_data() {
  if [[ "${EXPORT_SFT_DATA}" == "1" ]]; then
    if [[ ! -d "${SFT_INPUT_DIR}" ]]; then
      cat >&2 <<EOF
SFT input directory is missing: ${SFT_INPUT_DIR}

Environment setup will continue because FAIL_ON_MISSING_SFT_INPUT=0.
Generate the processed data first, then rerun:
  ${PYTHON_CMD} scripts/export_sft.py --input-dir ${SFT_INPUT_DIR} --out-dir ${SFT_OUT_DIR}
EOF
      if [[ "${FAIL_ON_MISSING_SFT_INPUT}" == "1" ]]; then
        exit 1
      fi
      return
    fi
    "${PYTHON_CMD}" scripts/export_sft.py \
      --input-dir "${SFT_INPUT_DIR}" \
      --out-dir "${SFT_OUT_DIR}"
  fi
}

verify_env() {
  "${PYTHON_CMD}" - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda:", torch.version.cuda)
    print("gpu_count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f"gpu[{i}]:", torch.cuda.get_device_name(i))
try:
    import flash_attn
    print("flash_attn:", getattr(flash_attn, "__version__", "unknown"))
except Exception as exc:
    print("flash_attn unavailable:", repr(exc))
PY
  llamafactory-cli version || llamafactory-cli --help >/dev/null
}

main() {
  prepare_python_env
  require_python
  install_torch
  install_llamafactory
  install_missing_core
  install_training_accelerators
  export_data
  verify_env

  cat <<EOF

LLaMA-Factory environment is ready.

Activate:
  source <CONDA_ENV_PATH>/bin/activate  # if using an existing training image
  # or source ${VENV_DIR}/bin/activate when USE_EXISTING_ENV=0

Train:
  export MODEL_NAME_OR_PATH=/path/to/Qwen3.5-9B-Instruct
  export NPROC_PER_NODE=8
  export TRAIN_FLASH_ATTN=disabled
  bash scripts/train_full_sft_b200.sh

Key overrides:
  USE_EXISTING_ENV=1
  PYTHON_BIN=/path/to/python3.11
  TORCH_INDEX_URL=${TORCH_INDEX_URL}
  LLAMAFACTORY_REF=${LLAMAFACTORY_REF}
  LLAMAFACTORY_EXTRAS=${LLAMAFACTORY_EXTRAS}
  LLAMAFACTORY_INSTALL_MODE=${LLAMAFACTORY_INSTALL_MODE}
  LLAMAFACTORY_REPO=${LLAMAFACTORY_REPO}
  LLAMAFACTORY_PIP_PACKAGE=${LLAMAFACTORY_PIP_PACKAGE}
  INSTALL_FLASH_ATTN=0
  INSTALL_DEEPSPEED=0
  EXPORT_SFT_DATA=0
  FAIL_ON_MISSING_SFT_INPUT=1
EOF
}

main "$@"
