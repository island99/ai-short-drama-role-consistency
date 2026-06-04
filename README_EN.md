# AI Short Drama Role Consistency

`role_creator` is a role-consistency training toolkit for short dramas and novel adaptations. It builds character behavior datasets, exports LLaMA-Factory training data, supports full-parameter SFT/DPO fine-tuning, and evaluates whether different characters produce distinguishable reactions under the same scenario.

[中文 README](README.md)

## Goal

The current target model is a `BehaviorExecutor`: given narrative context and a target character, it predicts the character's next behavior. Behavior can include dialogue, action, expression, inner thought, and local tone/action phrases.

The repository uses *Dream of the Red Chamber* as the first experimental corpus, but the pipeline is intended to generalize to other novels and short-drama adaptation workflows.

## What This Project Provides

- Character behavior data construction from long-form text.
- Optional LLM-assisted refinement for higher-quality behavior spans.
- SFT data export in LLaMA-Factory-compatible Alpaca format.
- DPO preference data export with `chosen` and `rejected` responses.
- Full-parameter SFT training scripts for B200-style multi-GPU environments.
- Full-parameter DPO training scripts using DeepSpeed ZeRO-3.
- Evaluation scripts for validation loss, generated samples, role reaction comparison, and role distinctness scoring.

## Repository Layout

```text
src/role_creator/                 Core data construction package
scripts/call_qwen.py              OpenAI-compatible endpoint smoke test
scripts/export_sft.py             Export SFT data for LLaMA-Factory
scripts/export_dpo.py             Export DPO preference data
scripts/setup_llamafactory_env.sh Setup LLaMA-Factory training environment
scripts/train_full_sft_b200.sh    Run full-parameter SFT
scripts/train_full_dpo_b200.sh    Run full-parameter DPO
scripts/evaluate_sft.sh           Evaluate SFT outputs
scripts/compare_role_reactions.sh Generate same-scenario role comparisons
scripts/evaluate_role_distinctness.py Analyze role distinctness from comparison JSONL
training/llamafactory/            LLaMA-Factory YAML and DeepSpeed configs
data/processed/                   Generated source data, ignored by Git
data/llamafactory/                Exported training data, ignored by Git
saves/                            Model outputs, ignored by Git
```

## Local Development

```bash
pip install -e ".[dev]"
role-creator --help
pytest
```

## OpenAI-Compatible Endpoint Smoke Test

The endpoint is intentionally not hard-coded. Configure it with environment variables or CLI flags.

```bash
export OPENAI_BASE_URL="<your-openai-compatible-endpoint>/v1"
export OPENAI_MODEL="<your-model-name>"
export OPENAI_API_KEY="<your-api-key-or-EMPTY>"

python3 scripts/call_qwen.py \
  --prompt "Reply with only: OK" \
  --max-tokens 16 \
  --timeout 30
```

Expected output:

```text
OK
```

## Build Character Behavior Data

The default experiment uses four target roles:

```text
Daiyu / Baoyu / Baochai / Fengjie
```

Example command:

```bash
role-creator 红楼梦.txt \
  --characters "黛玉,宝玉,宝钗,凤姐" \
  --aliases "黛玉=林黛玉|林妹妹|颦儿|潇湘妃子,宝玉=贾宝玉|宝二爷|怡红公子|宝兄弟,宝钗=薛宝钗|宝姐姐|蘅芜君,凤姐=王熙凤|凤姐儿|凤丫头|琏二奶奶|凤辣子" \
  --use-llm-refine \
  --llm-context-chars 1200 \
  --llm-timeout 30 \
  --llm-progress-every 200 \
  --llm-max-output-chars 240 \
  --local-multiplier 3 \
  --none-ratio 0.25 \
  --max-prompt-chars 2200 \
  --out data/processed/hongloumeng_four_llm_local
```

Expected generated files:

```text
data/processed/hongloumeng_four_llm_local/
  stats.json
  mask_behavior_train.jsonl
  mask_behavior_val.jsonl
  mask_behavior_test.jsonl
  role_classifier_train.jsonl
  role_classifier_val.jsonl
  role_classifier_test.jsonl
```

## Export SFT Data

```bash
python3 scripts/export_sft.py \
  --input-dir data/processed/hongloumeng_four_llm_local \
  --out-dir data/llamafactory/hongloumeng_sft
```

Output:

```text
data/llamafactory/hongloumeng_sft/
  dataset_info.json
  hongloumeng_sft_train.json
  hongloumeng_sft_val.json
  hongloumeng_sft_test.json
```

## Training Environment

The training scripts assume a multi-GPU environment with a preinstalled PyTorch stack. Avoid reinstalling `torch` by default, and keep flash attention disabled unless the environment is known to be compatible.

Example setup:

```bash
cd <REMOTE_ROLE_CREATOR_DIR>

export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
export PIP_TRUSTED_HOST=mirrors.aliyun.com
export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu130

pip uninstall -y deepspeed kernels kernels-data

pip install \
  "transformers==4.57.1" \
  "peft==0.17.1" \
  "trl==0.24.0" \
  "huggingface-hub==0.36.2" \
  "deepspeed==0.16.9"

USE_EXISTING_ENV=1 \
INSTALL_TORCH=0 \
INSTALL_FLASH_ATTN=0 \
INSTALL_DEEPSPEED=0 \
INSTALL_MISSING_CORE=1 \
LLAMAFACTORY_INSTALL_MODE=pip \
bash scripts/setup_llamafactory_env.sh
```

## Full-Parameter SFT

Set `MODEL_NAME_OR_PATH` to the base model directory before training.

```bash
cd <REMOTE_ROLE_CREATOR_DIR>
source <CONDA_ENV_PATH>/bin/activate

export MODEL_NAME_OR_PATH=<BASE_MODEL_PATH>
export NPROC_PER_NODE=8
export TRAIN_FLASH_ATTN=disabled
export EVAL_STEPS=25
export SAVE_STEPS=25
export LOGGING_STEPS=5

# Optional W&B reporting. Never commit real keys.
# export WANDB_PROJECT=llamafactory
# export WANDB_ENTITY=<your-wandb-entity>
# export WANDB_API_KEY=<your-wandb-api-key>

bash scripts/train_full_sft_b200.sh
```

Outputs:

```text
saves/hongloumeng/qwen35_9b_full_sft
logs/train_YYYYMMDD_HHMMSS/
```

## Evaluate SFT

```bash
cd <REMOTE_ROLE_CREATOR_DIR>
source <CONDA_ENV_PATH>/bin/activate

export WANDB_DISABLED=true
export WANDB_MODE=disabled
export REPORT_TO=none

scripts/evaluate_sft.sh eval
```

Evaluate the test split:

```bash
DATASET=hongloumeng_sft_test scripts/evaluate_sft.sh eval
```

Generate sample outputs:

```bash
scripts/evaluate_sft.sh sample
```

## Same-Scenario Role Comparison

Use this to inspect how different characters respond to the same context.

```bash
MODEL_PATH=saves/hongloumeng/qwen35_9b_full_sft \
SCENARIO_LIMIT=12 \
MAX_NEW_TOKENS=160 \
DO_SAMPLE=false \
scripts/compare_role_reactions.sh
```

Outputs:

```text
saves/hongloumeng/role_compare_YYYYMMDD_HHMMSS/role_compare.md
saves/hongloumeng/role_compare_YYYYMMDD_HHMMSS/role_compare.jsonl
```

Analyze role distinctness:

```bash
latest=$(ls -td saves/hongloumeng/role_compare_* | head -1)
python3 scripts/evaluate_role_distinctness.py \
  "${latest}/role_compare.jsonl" \
  --out "${latest}/role_distinctness_report.md"
cat "${latest}/role_distinctness_report.md"
```

The report includes average text similarity, role distinctness, near-duplicate scenes, length distribution by role, role marker hit rate, most similar role pairs, most different role pairs, and human-check examples.

## Export DPO Preference Data

```bash
cd <REMOTE_ROLE_CREATOR_DIR>
source <CONDA_ENV_PATH>/bin/activate

python3 scripts/export_dpo.py \
  --input-dir data/processed/hongloumeng_four_llm_local \
  --out-dir data/llamafactory/hongloumeng_dpo
```

Output:

```text
data/llamafactory/hongloumeng_dpo/
  dataset_info.json
  hongloumeng_dpo_train.json
  hongloumeng_dpo_val.json
  hongloumeng_dpo_test.json
```

DPO data construction:

```text
chosen   = original target response
rejected = wrong-role response of the same span type, or a generic bland negative
```

## Full-Parameter DPO

The current DPO setup uses LLaMA-Factory with full-parameter fine-tuning and DeepSpeed ZeRO-3.

```bash
cd <REMOTE_ROLE_CREATOR_DIR>
source <CONDA_ENV_PATH>/bin/activate

export MODEL_NAME_OR_PATH=saves/hongloumeng/qwen35_9b_full_sft
export REF_MODEL_NAME_OR_PATH=saves/hongloumeng/qwen35_9b_full_sft
export NPROC_PER_NODE=8
export TRAIN_FLASH_ATTN=disabled
export EVAL_STEPS=25
export SAVE_STEPS=25
export LOGGING_STEPS=5

export WANDB_PROJECT=llamafactory
export WANDB_ENTITY=<your-wandb-entity>
export WANDB_API_KEY=<your-wandb-api-key>

bash scripts/train_full_dpo_b200.sh
```

Offline/no-W&B run:

```bash
unset WANDB_API_KEY
export WANDB_DISABLED=true
export REPORT_TO=none
bash scripts/train_full_dpo_b200.sh
```

Outputs:

```text
saves/hongloumeng/qwen35_9b_full_dpo
logs/dpo_YYYYMMDD_HHMMSS/
```

Evaluate DPO role behavior:

```bash
MODEL_PATH=saves/hongloumeng/qwen35_9b_full_dpo \
SCENARIO_LIMIT=12 \
MAX_NEW_TOKENS=160 \
DO_SAMPLE=false \
scripts/compare_role_reactions.sh

latest=$(ls -td saves/hongloumeng/role_compare_* | head -1)
python3 scripts/evaluate_role_distinctness.py \
  "${latest}/role_compare.jsonl" \
  --out "${latest}/role_distinctness_report.md"
cat "${latest}/role_distinctness_report.md"
```

## Privacy and Secret Handling

- Do not commit internal endpoints, private training URLs, cluster config paths, API keys, or W&B keys.
- Configure private values through environment variables.
- Keep personal command notes in `.local/`; this directory is ignored by Git.
- If a real key was committed in any private history, rotate or revoke it before publishing.

## GitHub

Public repository:

```text
git@github.com:island99/ai-short-drama-role-consistency.git
```

Project description:

```text
A role-consistency training toolkit for short dramas and novel adaptations, supporting character behavior data construction, SFT/DPO fine-tuning, and evaluation of role-specific reactions under shared scenarios.
```
