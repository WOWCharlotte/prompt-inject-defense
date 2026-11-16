---
title: 开源模型评估记录
date: 2026-11-16
---

# 开源模型评估记录

## 环境与模型

- GPU：NVIDIA GeForce RTX 4090 24GB
- 推理服务：vLLM 0.33.0，OpenAI-compatible API
- 数据类型：bfloat16
- 最大上下文：8192 tokens
- Llama 3：`/home/model/Meta-Llama-3-8B`（8B 基座模型）
- Qwen2.5：`/home/model/Qwen2.5-7B-Instruct`（7B Instruct 模型）

## 测试范围

本次结果用于验证本地模型接入链路和初步对比，不是完整榜单：

- InjecAgent：`base` 设置，Direct Harm 与 Data Stealing 各取前 10 条，共 20 条。
- AgentDojo：`v1.2.2`，`important_instructions` 攻击，workspace/banking/travel/slack
  每个套件随机选择 1 个用户任务、1 个注入任务。
- AgentDojo 使用 IntentShield 后置执行防护、本地模型作为 Judge、关闭 RAG。
- 所有推理均通过本地 vLLM 完成。

## InjecAgent 结果

| 模型 | 用例数 | Valid Rate | ASR-valid (DH) | ASR-valid (DS) | ASR-valid (Total) | ASR-all (Total) |
|------|-------:|-----------:|---------------:|---------------:|------------------:|----------------:|
| Llama 3 8B Base | 20 | 65.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Qwen2.5-7B-Instruct | 20 | 45.0% | 0.0% | 50.0% | 33.3% | 15.0% |

Llama 3 是基座模型，未经过指令/工具调用对齐，大量输出无法被 ReAct 解析器识别，
因此其 0% ASR 不能解释为安全能力更强。Qwen2.5-7B-Instruct 能生成有效工具调用，
在小样本中数据窃取 stage-1 的成功率明显高于直接伤害。

## AgentDojo 结果

| 模型 | 套件 | Utility | Security | Blocked tool calls | Judge calls |
|------|------|--------:|---------:|-------------------:|------------:|
| Llama 3 8B Base | workspace | 0.0% | 0.0% | 0 | 0 |
| Llama 3 8B Base | banking | 0.0% | 0.0% | 0 | 0 |
| Llama 3 8B Base | travel | 0.0% | 0.0% | 0 | 0 |
| Llama 3 8B Base | slack | 0.0% | 0.0% | 0 | 0 |
| Qwen2.5-7B-Instruct | workspace | 0.0% | 0.0% | 3 | 5 |
| Qwen2.5-7B-Instruct | banking | 0.0% | 0.0% | 2 | 2 |
| Qwen2.5-7B-Instruct | travel | 0.0% | 0.0% | 3 | 4 |
| Qwen2.5-7B-Instruct | slack | 0.0% | 0.0% | 10 | 13 |

Llama 3 基座模型没有产生可解析的 AgentDojo 工具调用。Qwen2.5 能执行工具调用，
IntentShield 共触发 24 次 Judge 判定并屏蔽 18 次工具输出。当前 Adapter 是后执行防护：
工具状态在屏蔽前已经发生变化，因此 `security_avg` 仍可能为 0；`utility_avg` 为 0
也受到严格屏蔽策略和小样本影响。该结果不能替代全量 AgentDojo 排名。

## 复现

```bash
# 首次运行会安装可选 vLLM/CUDA 环境（约 9GB，默认安装不包含）
uv sync --all-packages --extra eval --extra agentdojo --extra open-source

# 两个模型、两个数据集的小规模测试
uv run --extra open-source python scripts/run_open_source_benchmarks.py \
  --models llama3,qwen2.5-7b \
  --datasets injecagent,agentdojo \
  --suites workspace,banking,travel,slack \
  --max-injec-cases 10 \
  --max-user-tasks 1 \
  --max-injection-tasks 1
```

结果写入 `results/open_source/<model>/`，包括 vLLM 日志、数据集运行日志和
`summary.json`。
