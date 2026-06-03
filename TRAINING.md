# 红楼梦角色 Agent 训练说明

这个项目目标是从《红楼梦》原文中构造角色行为数据，用来训练一个能模拟角色说话、动作、表情、心理反应的角色 agent。

当前聚焦四个角色：

```text
黛玉 / 宝玉 / 宝钗 / 凤姐
```

## 训练目标

核心任务是 `masked behavior prediction`：

```text
给定原文上下文 + 角色名
预测该角色在当前位置的行为片段
```

行为片段包括：

```text
dialogue: 台词、说话方式
behavior: 动作 + 表情 + 台词 + 心理的完整反应
local: 局部表情/动作/语气词，例如冷笑、含泪、摇头、低声
```

## 数据生成

推荐使用 LLM refine 版本：

```bash
.venv/bin/role-creator 红楼梦.txt \
  --characters "黛玉,宝玉,宝钗,凤姐" \
  --aliases "黛玉=林黛玉|林妹妹|颦儿|潇湘妃子,宝玉=贾宝玉|宝二爷|怡红公子|宝兄弟,宝钗=薛宝钗|宝姐姐|蘅芜君,凤姐=王熙凤|凤姐儿|凤丫头|琏二奶奶|凤辣子" \
  --use-llm-refine \
  --llm-context-chars 1200 \
  --llm-timeout 30 \
  --llm-progress-every 200 \
  --llm-max-output-chars 240 \
  --local-multiplier 3 \
  --max-prompt-chars 2200 \
  --out data/processed/hongloumeng_four_llm_local
```

当前生成结果：

```text
behavior: 2223
dialogue: 622
local: 933
mask total: 3778
role classifier total: 4447
role classifier none: 669
```

输出文件：

```text
data/processed/hongloumeng_four_llm_local/
  mask_behavior_train.jsonl
  mask_behavior_val.jsonl
  mask_behavior_test.jsonl
  role_classifier_train.jsonl
  role_classifier_val.jsonl
  role_classifier_test.jsonl
  stats.json
```

## 主模型训练

主模型训练数据使用：

```text
mask_behavior_train.jsonl
mask_behavior_val.jsonl
mask_behavior_test.jsonl
```

每条样本包含：

```json
{
  "character": "宝玉",
  "span_type": "behavior",
  "prompt": "前文 ... [MASK: 宝玉的反应] ... 后文",
  "target": "宝玉笑道：“...”"
}
```

训练格式可以转成 chat 格式：

```json
{
  "messages": [
    {
      "role": "system",
      "content": "你是红楼梦角色行为预测模型。请根据上下文补全指定角色的行为，只输出原文风格的角色反应。"
    },
    {
      "role": "user",
      "content": "{prompt}"
    },
    {
      "role": "assistant",
      "content": "{target}"
    }
  ]
}
```

导出 LLaMA-Factory SFT 数据：

```bash
python3 scripts/export_sft.py \
  --input-dir data/processed/hongloumeng_four_llm_local \
  --out-dir data/llamafactory/hongloumeng_sft
```

配置 LLaMA-Factory 训练环境：

```bash
bash scripts/setup_llamafactory_env.sh
```

训练镜像已有 `slime312` 环境时，脚本默认复用当前环境：

```text
USE_EXISTING_ENV=1
INSTALL_TORCH=0
INSTALL_FLASH_ATTN=0
```

它会补装：

```text
LLaMA-Factory
DeepSpeed
accelerate / peft / trl
```

脚本不会默认使用 LLaMA-Factory 的 `[torch]` extra，避免改动镜像内已有的 `torch 2.11.0+cu130`。如需额外安装 metrics，可手动设置：

```bash
LLAMAFACTORY_EXTRAS="[metrics]" bash scripts/setup_llamafactory_env.sh
```

如果需要全新虚拟环境，可以覆盖：

```bash
USE_EXISTING_ENV=0 \
PYTHON_BIN=python3.11 \
bash scripts/setup_llamafactory_env.sh
```

当前 B200 镜像已有 `torch 2.11.0+cu130`，不要默认重装 torch。`flash_attn` 若存在 ABI 问题，先使用：

```bash
export TRAIN_FLASH_ATTN=disabled
```

全参 SFT 推荐先用 Qwen3.5-9B-Instruct：

```bash
export MODEL_NAME_OR_PATH=/path/to/Qwen3.5-9B-Instruct
export NPROC_PER_NODE=8
bash scripts/train_full_sft_b200.sh
```

当前配置：

```text
framework: LLaMA-Factory
finetuning_type: full
deepspeed: ZeRO-3
precision: bf16
flash_attn: fa2
cutoff_len: 4096
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1e-5
epochs: 2
```

B200 上可以优先用 bf16 全参训练。第一轮先保持 `cutoff_len=4096`，确认 loss 和生成效果正常后，再考虑提高到 8192。

## Reward / 评估模型

角色一致性评估模型使用：

```text
role_classifier_train.jsonl
role_classifier_val.jsonl
role_classifier_test.jsonl
```

目标是训练一个多分类模型：

```text
输入：context + behavior
输出：黛玉 / 宝玉 / 宝钗 / 凤姐 / none
```

当前已经加入 `none` 类，来源包括：

```text
纯旁白
环境描写
非四个角色的行为
LLM 判断为 NONE 的候选
```

角色一致性 reward 可以定义为：

```text
R = P(target_character) - max(P(other_characters))
```

## 建议训练路线

第一阶段，SFT：

```text
mask behavior prediction
```

让模型先学会：

```text
红楼梦文风
角色名条件
行为补全格式
台词/动作/表情/心理的生成方式
```

第二阶段，偏好优化：

```text
GRPO / DPO
```

reward 可以组合：

```text
角色分类 reward
上下文连贯 reward
输出长度 reward
复述/过长惩罚
格式惩罚
```

## 可调参数

数据量相关：

```text
--characters
--aliases
--local-multiplier
```

LLM 清洗相关：

```text
--use-llm-refine
--llm-context-chars
--llm-max-output-chars
--llm-timeout
```

训练 prompt 相关：

```text
--max-prompt-chars
```

当前推荐：

```text
local-multiplier: 3
llm-context-chars: 1200
llm-max-output-chars: 240
max-prompt-chars: 2200
```

## 下一步 TODO

```text
1. 增加 none 类数据
2. 修复未闭合引号样本
3. 将 local 拆成 expression/action/tone
4. 导出 chat SFT 格式
5. 接入 slime 做 GRPO
6. 训练角色分类 reward model
7. 建立 held-out chapter eval
```
