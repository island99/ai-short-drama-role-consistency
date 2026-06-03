#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

DEFAULT_MODEL_DIR="${DEFAULT_MODEL_DIR:-saves/hongloumeng/qwen35_9b_full_sft}"
MODEL_PATH="${MODEL_PATH:-}"
OUT_DIR="${OUT_DIR:-saves/hongloumeng/role_compare_$(date +%Y%m%d_%H%M%S)}"
OUT_MD="${OUT_MD:-${OUT_DIR}/role_compare.md}"
OUT_JSONL="${OUT_JSONL:-${OUT_DIR}/role_compare.jsonl}"
SCENARIOS_FILE="${SCENARIOS_FILE:-}"
SCENARIO_LIMIT="${SCENARIO_LIMIT:-12}"
ROLES="${ROLES:-黛玉,宝玉,宝钗,凤姐}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-160}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
DO_SAMPLE="${DO_SAMPLE:-true}"

export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export REPORT_TO="${REPORT_TO:-none}"

usage() {
  cat <<'USAGE'
Usage:
  scripts/compare_role_reactions.sh

Generate side-by-side role reactions for the same scene backgrounds.

Important env vars:
  MODEL_PATH        Fine-tuned model/checkpoint path.
                    Default: newest complete checkpoint under DEFAULT_MODEL_DIR.
                    Can be a full Hugging Face model or a LoRA adapter directory.
  BASE_MODEL_PATH   Base model path for LoRA adapter evaluation.
                    Default: read from adapter_config.json.
  TOKENIZER_PATH    Tokenizer path for LoRA adapter evaluation.
                    Default: adapter tokenizer when present, otherwise base model.
  DEFAULT_MODEL_DIR Training output directory.
                    Default: saves/hongloumeng/qwen35_9b_full_sft
  SCENARIO_LIMIT    Number of scene backgrounds to use. Default: 12
  ROLES             Comma-separated roles. Default: 黛玉,宝玉,宝钗,凤姐
  OUT_DIR           Output directory.
  MAX_NEW_TOKENS    Generation length. Default: 160
  DO_SAMPLE         true/false. Default: true

Outputs:
  ${OUT_DIR}/role_compare.md
  ${OUT_DIR}/role_compare.jsonl
USAGE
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

has_adapter_files() {
  local path="$1"
  [[ -f "${path}/adapter_config.json" ]] || return 1
  [[ -f "${path}/adapter_model.safetensors" ]] && return 0
  [[ -f "${path}/adapter_model.bin" ]] && return 0
  return 1
}

has_loadable_files() {
  local path="$1"
  has_model_files "${path}" || has_adapter_files "${path}"
}

resolve_model_path() {
  local candidate="${MODEL_PATH:-${DEFAULT_MODEL_DIR}}"
  local latest_checkpoint=""

  if [[ -d "${candidate}" ]]; then
    latest_checkpoint="$(find "${candidate}" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -1)"
  fi

  if [[ -z "${MODEL_PATH}" ]]; then
    if has_loadable_files "${DEFAULT_MODEL_DIR}"; then
      MODEL_PATH="${DEFAULT_MODEL_DIR}"
    elif [[ -n "${latest_checkpoint}" ]] && has_loadable_files "${latest_checkpoint}"; then
      MODEL_PATH="${latest_checkpoint}"
      echo "Using latest checkpoint: ${MODEL_PATH}"
    else
      MODEL_PATH="${DEFAULT_MODEL_DIR}"
    fi
  elif [[ -d "${MODEL_PATH}" ]] && ! has_loadable_files "${MODEL_PATH}" && [[ -n "${latest_checkpoint}" ]] && has_loadable_files "${latest_checkpoint}"; then
    echo "MODEL_PATH is an output directory without complete model files; using latest checkpoint: ${latest_checkpoint}"
    MODEL_PATH="${latest_checkpoint}"
  fi

  if [[ ! -e "${MODEL_PATH}" ]]; then
    echo "MODEL_PATH does not exist: ${MODEL_PATH}" >&2
    find saves -maxdepth 4 -type d -name 'checkpoint-*' 2>/dev/null | sort >&2 || true
    exit 1
  fi

  if ! has_loadable_files "${MODEL_PATH}"; then
    echo "MODEL_PATH exists but does not look like a loadable Hugging Face model or LoRA adapter: ${MODEL_PATH}" >&2
    find saves -maxdepth 4 -type d -name 'checkpoint-*' 2>/dev/null | sort >&2 || true
    exit 1
  fi
}

case "${1:-}" in
  -h|--help|help)
    usage
    exit 0
    ;;
esac

resolve_model_path
mkdir -p "${OUT_DIR}"

export MODEL_PATH OUT_MD OUT_JSONL SCENARIOS_FILE SCENARIO_LIMIT ROLES MAX_NEW_TOKENS TEMPERATURE TOP_P DO_SAMPLE

python - <<'PY'
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_SCENARIOS = [
    {
        "title": "宝玉失言赔笑",
        "context": "怡红院中，宝玉因一句玩笑说得轻薄，众人都笑了，屋里一时热闹。那人却坐在窗下不语，手里慢慢理着帕子。宝玉走近赔笑道：“我不过是一时糊涂，你别往心里去。”",
    },
    {
        "title": "秋雨误会",
        "context": "秋雨连绵，园中石径湿滑。丫鬟误传一句话，说宝玉夜里曾在别处久坐，众人听了神色各异。宝玉忙分辩道：“原不是你们想的那样，不过因雨大，暂避了一时。”",
    },
    {
        "title": "诗社迟到",
        "context": "海棠诗社约在午后起题，众人都已落座，茶也换过一巡。宝玉姗姗来迟，衣襟上还沾着花瓣，笑道：“我来迟了，该罚该罚，只求各位饶我这一遭。”",
    },
    {
        "title": "丫鬟摔盏",
        "context": "晚间屋里点灯，一个小丫鬟失手打碎茶盏，吓得跪在地上不敢抬头。众人一时都静了，外头风声吹得窗纸微响。那丫鬟颤声道：“都是我的不是，求主子饶了我。”",
    },
    {
        "title": "贾母赏物",
        "context": "贾母新得几样精巧玩物，命人拿来给众人挑选。众人推让了一回，偏有一件颜色最艳、做工最好，人人都看在眼里，却不好先开口。贾母笑道：“你们只管说，别都装斯文。”",
    },
    {
        "title": "宝玉病后初起",
        "context": "宝玉病后初起，脸色尚有些苍白，仍强撑着来园中见众人。众人劝他回去歇着，他却笑道：“闷了这些日子，好容易见着你们，哪里就又回去了。”",
    },
    {
        "title": "风筝断线",
        "context": "春日放风筝，众人正看得高兴，忽然线断了，风筝飘过墙头不见。一个小丫鬟急得跺脚，说：“才放起来就没了，真真可惜。”众人都望着天边。",
    },
    {
        "title": "外客夸赞",
        "context": "有外客听闻园中人物才貌，随口夸赞一句：“府里这些姑娘公子，真是神仙一样。”众人听了，有人含笑，有人低头。宝玉笑道：“这话若叫老太太听了，越发得意了。”",
    },
    {
        "title": "旧诗被翻出",
        "context": "整理书匣时，忽然翻出一张旧日诗稿，纸色微黄，字迹却还清楚。众人围着看，认出是从前一场小聚时所作。有人笑道：“这诗如今看着，倒比当日更有意思。”",
    },
    {
        "title": "错送礼物",
        "context": "小厮送礼时弄错了包裹，把原该送往别处的香囊递到这里。拆开后众人才发现不是自己的东西，一时又好笑又尴尬。小厮忙赔罪道：“我糊涂该打，求主子示下。”",
    },
    {
        "title": "夜谈将散",
        "context": "夜已深了，众人围炉说话，话头正浓，却听外头更鼓响过。丫鬟进来提醒该歇了，众人一时都觉意犹未尽。宝玉叹道：“偏到有趣处，时候又不饶人。”",
    },
    {
        "title": "账目短缺",
        "context": "管事媳妇来回一笔小账，说采买花木的银子短了一些，账面上却一时对不上。屋中人听了都看向桌上的账册。那媳妇低声道：“我再查一遍，只怕是底下人记错了。”",
    },
]


def load_scenarios() -> list[dict]:
    path = os.environ.get("SCENARIOS_FILE", "").strip()
    if not path:
        return DEFAULT_SCENARIOS
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"SCENARIOS_FILE does not exist: {p}")
    if p.suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        return data
    scenarios = []
    for i, block in enumerate(p.read_text(encoding="utf-8").split("\n---\n"), 1):
        text = block.strip()
        if text:
            scenarios.append({"title": f"custom-{i}", "context": text})
    return scenarios


def make_prompt(role: str, context: str) -> str:
    return (
        f"请补全【{role}】在 [MASK] 处的台词或行为反应。\n\n"
        f"{context}\n\n"
        f"[MASK: {role}的反应]"
    )


def generate(model, tok, prompt: str, max_new_tokens: int, do_sample: bool, temperature: float, top_p: float) -> str:
    system = "你是红楼梦角色行为预测模型。请根据上下文补全指定角色的行为，只输出原文风格的角色反应，不要解释。"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    if hasattr(tok, "apply_chat_template"):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = system + "\n\n" + prompt
    inputs = tok(text, return_tensors="pt").to(model.device)
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "repetition_penalty": 1.05,
    }
    if do_sample:
        kwargs.update({"temperature": temperature, "top_p": top_p})
    with torch.no_grad():
        out = model.generate(**inputs, **kwargs)
    return tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def load_tokenizer_and_model(model_path: str):
    path = Path(model_path)
    adapter_config = path / "adapter_config.json"

    if adapter_config.exists():
        from peft import PeftModel

        config = json.loads(adapter_config.read_text(encoding="utf-8"))
        base_model_path = os.environ.get("BASE_MODEL_PATH") or config.get("base_model_name_or_path")
        if not base_model_path:
            raise SystemExit("LoRA adapter detected, but BASE_MODEL_PATH is not set and adapter_config.json has no base_model_name_or_path.")

        tokenizer_path = os.environ.get("TOKENIZER_PATH")
        if not tokenizer_path:
            tokenizer_path = model_path if (path / "tokenizer_config.json").exists() else base_model_path

        print(f"Loading tokenizer: {tokenizer_path}")
        print(f"Loading base model: {base_model_path}")
        print(f"Loading LoRA adapter: {model_path}")
        tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base_model, model_path)
        return tok, model

    print(f"Loading model: {model_path}")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    return tok, model


model_path = os.environ["MODEL_PATH"]
roles = [x.strip() for x in os.environ["ROLES"].split(",") if x.strip()]
limit = int(os.environ["SCENARIO_LIMIT"])
max_new_tokens = int(os.environ["MAX_NEW_TOKENS"])
temperature = float(os.environ["TEMPERATURE"])
top_p = float(os.environ["TOP_P"])
do_sample = os.environ["DO_SAMPLE"].lower() not in {"0", "false", "no"}
out_md = Path(os.environ["OUT_MD"])
out_jsonl = Path(os.environ["OUT_JSONL"])

scenarios = load_scenarios()[:limit]

tok, model = load_tokenizer_and_model(model_path)
model.eval()

out_md.parent.mkdir(parents=True, exist_ok=True)
with out_md.open("w", encoding="utf-8") as md, out_jsonl.open("w", encoding="utf-8") as js:
    md.write("# Role Reaction Comparison\n\n")
    md.write(f"- model: `{model_path}`\n")
    md.write(f"- roles: {', '.join(roles)}\n")
    md.write(f"- scenarios: {len(scenarios)}\n")
    md.write(f"- max_new_tokens: {max_new_tokens}\n")
    md.write(f"- do_sample: {do_sample}\n\n")

    for s_idx, scene in enumerate(scenarios, 1):
        title = scene.get("title") or f"scene-{s_idx}"
        context = scene["context"].strip()
        md.write(f"## {s_idx}. {title}\n\n")
        md.write("**Background**\n\n")
        md.write(context + "\n\n")

        for role in roles:
            prompt = make_prompt(role, context)
            pred = generate(model, tok, prompt, max_new_tokens, do_sample, temperature, top_p)
            record = {
                "scene_index": s_idx,
                "title": title,
                "role": role,
                "context": context,
                "prompt": prompt,
                "prediction": pred,
            }
            js.write(json.dumps(record, ensure_ascii=False) + "\n")
            md.write(f"### {role}\n\n")
            md.write(pred + "\n\n")
        md.write("\n")

print(f"Wrote markdown: {out_md}")
print(f"Wrote jsonl: {out_jsonl}")
PY
