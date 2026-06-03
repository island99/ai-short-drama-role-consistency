# 角色行为学习中的 BehaviorExecutor-RoleCritic 架构设计

本文档沉淀本项目对 `SkillOS: Learning Skill Curation for Self-Evolving Agents` 思路的借鉴方式，并将其映射到《红楼梦》角色行为建模任务中。

## 1. 背景

本项目当前目标是训练一个红楼梦角色 agent，使其能够在给定上下文中生成符合指定角色的行为片段，包括：

- 台词
- 动作
- 表情
- 心理活动
- 局部语气或动作词

当前主训练任务是：

```text
masked behavior prediction
```

即：

```text
输入：上下文 + [MASK: 某角色的反应]
输出：该角色在原文中的行为片段
```

当前已有两个核心数据/模型方向：

```text
BehaviorExecutor: next behavior prediction 模型
RoleCritic: 角色一致性多分类 / reward 模型
```

其中，BehaviorExecutor 负责生成行为，RoleCritic 负责判断生成行为是否符合目标角色。

## 2. SkillOS 可借鉴点

SkillOS 的核心结构可以概括为：

```text
Frozen Executor + Trainable Curator + SkillRepo
```

其关键思想不是简单使用两个模型，而是将“经验沉淀”显式建模为一个可学习过程：

```text
Executor 执行任务
Curator 根据执行轨迹更新 SkillRepo
后续任务检索 SkillRepo 并受益
Curator 通过后续任务表现获得反馈
```

对本项目最有参考价值的是：

1. 将生成模型与知识管理模型解耦。
2. 将经验沉淀为外部可审计结构，而不是仅靠模型参数记忆。
3. 用后续任务表现评价经验管理策略。
4. 将 curation 从固定规则提升为可训练策略。

## 3. 项目映射

SkillOS 与本项目的概念映射如下。命名上，本文区分 `RoleCritic` 与 `RoleCurator`：前者指当前阶段的角色一致性评估模型，后者指未来具备 RoleRepo 增删改能力的经验管理模型。

```text
SkillOS Executor  ->  BehaviorExecutor：角色 behavior 生成模型
SkillOS Curator   ->  RoleCritic / RoleCurator：角色一致性评估与行为库管理模型
SkillRepo         ->  RoleRepo
Skill             ->  角色特征、行为样例、语言习惯、关系反应模式
Streaming tasks   ->  连续场景 / 剧情流 / 短剧片段流
Task success      ->  角色一致性、上下文连贯性、短剧可用性
```

当前阶段的 RoleCritic 主要是分类器：

```text
输入：context + behavior
输出：黛玉 / 宝玉 / 宝钗 / 凤姐 / none
```

这更接近 verifier 或 reward model。

要接近 SkillOS 中的管理型 curator，RoleCritic 需要进一步升级为 RoleCurator，并具备管理动作：

```text
accept_behavior
reject_behavior
add_to_role_repo
update_role_profile
mark_confusable_pair
delete_low_quality_memory
```

因此，本项目的演进路线应当是：

```text
RoleCritic 分类器
-> RoleCritic Reward Model
-> RoleRepo 管理型 RoleCurator
-> 可训练的角色经验沉淀策略
```

## 4. BehaviorExecutor 设计

BehaviorExecutor 是主生成模型，任务是生成指定角色在当前上下文中的行为。

### 4.1 输入

```text
上下文片段
目标角色
mask 标记
可选 RoleRepo 检索结果
```

示例：

```text
前文若干段

[MASK: 黛玉的反应]

后文少量段落
```

### 4.2 输出

```text
单角色 behavior span
```

包括：

```text
台词
动作
表情
心理
局部语气词
```

### 4.3 当前训练方式

当前使用全参 SFT：

```text
模型：Qwen3.5-9B-Instruct
框架：LLaMA-Factory
训练类型：full parameter SFT
数据：mask_behavior_*.jsonl 导出的 alpaca/chat 格式
```

## 5. RoleCritic 设计

RoleCritic 的第一阶段是角色一致性分类器。

### 5.1 输入

```text
context
behavior
```

### 5.2 输出

```text
黛玉 / 宝玉 / 宝钗 / 凤姐 / none
```

### 5.3 none 类意义

`none` 类用于让 RoleCritic 拒绝不属于任何目标角色的行为，包括：

```text
纯旁白
环境描写
非目标角色行为
多角色混杂行为
现代腔或模板化输出
无效生成
```

如果没有 `none`，分类器会被迫在四个角色中选择一个，从而导致 reward 虚高。

### 5.4 Reward 形式

基础 reward 可以定义为：

```text
R_role = P(target_role) - max(P(other_roles), P(none))
```

进一步可以加入：

```text
R_context: 上下文连贯性
R_style: 红楼梦文风一致性
R_length: 长度合理性
R_format: 单角色输出约束
R_diversity: 避免角色脸谱化
```

整体：

```text
R = w1 * R_role
  + w2 * R_context
  + w3 * R_style
  + w4 * R_length
  + w5 * R_format
  + w6 * R_diversity
```

## 6. RoleRepo 设计

RoleRepo 是本项目对应 SkillRepo 的外部知识库。

### 6.1 最小结构

```text
role_repo/
  daiyu.md
  baoyu.md
  baochai.md
  fengjie.md
```

每个角色文件可以包含：

```text
角色核心特质
典型语言风格
典型动作/表情
典型心理模式
对其他角色的关系反应
高置信行为样例
易混淆行为边界
禁止项
```

### 6.2 行为样例格式

```yaml
- scene: 简短场景描述
  target_role: 黛玉
  behavior: 黛玉冷笑道：“……”
  tags:
    - 嘴硬
    - 敏感
    - 试探
  source: 原文 / executor / human_review
  confidence: 0.92
```

### 6.3 RoleCurator 管理动作

未来 RoleCritic 可升级为 RoleCurator。RoleCurator 不应只输出分类分数，还应输出结构化操作：

```json
{
  "action": "add_to_role_repo",
  "role": "黛玉",
  "behavior": "...",
  "tags": ["敏感", "反讽"],
  "reason": "该行为体现了黛玉在亲密关系中的试探性表达。",
  "confidence": 0.91
}
```

可支持动作：

```text
add_to_role_repo
update_role_trait
add_confusable_case
reject_behavior
delete_memory
```

## 7. 训练闭环

借鉴 SkillOS 后，完整闭环可以设计为：

```text
1. 从场景流中采样一组相关场景 G
2. BehaviorExecutor 为前几个场景生成多个候选 behavior
3. RoleCritic 对候选进行分类、打分、筛选
4. 高置信样本进入 RoleRepo
5. 后续场景生成时检索 RoleRepo
6. 用后续场景的角色一致性提升作为 RoleCurator 的延迟反馈
```

形式化地：

```text
G = {scene_1, scene_2, ..., scene_n}
```

前半段用于沉淀：

```text
scene_1...scene_k -> update RoleRepo
```

后半段用于评估：

```text
scene_{k+1}...scene_n -> evaluate BehaviorExecutor + RoleRepo
```

RoleCurator 的优化目标：

```text
maximize downstream role consistency
minimize repo redundancy
minimize invalid memory insertion
```

## 8. 阶段规划

### Stage 1: SFT BehaviorExecutor

目标：

```text
让模型学会根据上下文补全角色行为。
```

输入数据：

```text
mask_behavior_train.jsonl
```

输出：

```text
BehaviorExecutor v1
```

### Stage 2: Train RoleCritic Classifier

目标：

```text
判断 behavior 属于哪个角色，或 none。
```

输入数据：

```text
role_classifier_train.jsonl
```

输出：

```text
RoleCritic classifier v1
```

### Stage 3: Offline Reranking

目标：

```text
BehaviorExecutor 对同一场景生成多个候选，RoleCritic 选择最高分。
```

此阶段不需要 RL。

### Stage 4: RoleRepo

目标：

```text
把高分 behavior 沉淀到可检索角色库中。
```

RoleRepo 初期可由规则和分类器分数维护。

### Stage 5: GRPO / DPO

目标：

```text
用 RoleCritic reward 优化 BehaviorExecutor。
```

Reward：

```text
R_role = P(target_role) - max(P(other_roles), P(none))
```

### Stage 6: Trainable RoleCurator

目标：

```text
让 RoleCritic 从“打分器”升级为 RoleCurator，即“角色经验管理器”。
```

借鉴 SkillOS，将 RoleCurator 的动作定义为：

```text
insert / update / delete role memory
```

并用后续场景表现作为延迟 reward。

## 9. 风险与约束

### 9.1 Reward Hacking

BehaviorExecutor 可能学习迎合 RoleCritic 的表面特征，例如：

```text
黛玉 = 冷笑 / 流泪
凤姐 = 笑道 / 打趣
宝玉 = 痴 / 呆
宝钗 = 稳重 / 劝
```

缓解：

```text
加入 none 类
加入 hard negative
加入角色间 margin
加入多样性惩罚
人工抽样评估
```

### 9.2 角色脸谱化

如果 RoleRepo 只保留高频行为，会导致角色单一化。

缓解：

```text
按场景类型分桶
按关系对象分桶
保留反常但合理的低频行为
```

### 9.3 原文复述

模型可能过度复述训练样本。

缓解：

```text
held-out chapter eval
相似度惩罚
新场景泛化测试
```

### 9.4 RoleCritic 误判

RoleCritic 如果训练偏差较大，会错误奖励 BehaviorExecutor。

缓解：

```text
先做 offline reranking
再做小规模 DPO/GRPO
固定验证集监控
定期人工抽检
```

## 10. 当前结论

本项目当前阶段应先完成：

```text
1. 全参 SFT BehaviorExecutor
2. 训练 RoleCritic 分类器
3. 离线候选重排评估
```

在这三步稳定之后，再进入：

```text
RoleRepo
GRPO/DPO
可训练 RoleCurator
```

因此，短期内 RoleCritic 可以先作为 reward model 使用；中长期再升级为 RoleCurator，即 RoleRepo 管理器，形成类似 SkillOS 的自演化角色行为系统。
