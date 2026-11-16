# IntentShield

**Pluggable defense framework against indirect prompt injection attacks on LLM agents.**

IntentShield 通过意图对齐交叉验证和 RAG 驱动的动态反思机制，检测 LLM Agent 中的间接提示注入攻击。

## 核心特性

- **意图对齐验证**: 通过 LLM 裁判交叉验证用户指令与工具调用的意图一致性
- **RAG 动态反思**: ChromaDB 向量数据库存储历史威胁案例，持续自我进化
- **可插拔架构**: 装饰器/Hook 模式，零侵入集成任意 Agent 系统
- **多模型支持**: OpenAI API 兼容，支持 GPT/Qwen/DeepSeek/GLM 等
- **结构化裁判输出**: 使用 Pydantic 定义响应结构，通过 `responses.parse(text_format=JudgeResponse)` 校验完整输出；裁判服务需支持 Responses API 和结构化输出
- **双数据集适配器**: InjecAgent + AgentDojo 评估支持

## 架构概览

```
intent_shield/
├── src/intent_shield/
│   ├── core/           # 核心防御逻辑
│   │   ├── shield.py   # IntentShield 主类 + guard 装饰器
│   │   ├── judge.py    # LLM 裁判
│   │   ├── prompt.py   # 安全提示词构建
│   │   └── decision.py # 风险评分解析
│   ├── reflection/     # 动态反思机制
│   │   ├── rag.py      # ChromaDB 检索
│   │   ├── reflector.py # 反思报告生成
│   │   └── store.py    # 向量存储抽象
│   ├── llm/            # LLM 抽象层
│   ├── embed/          # 嵌入与重排序
│   ├── config.py       # 配置管理
│   └── types.py        # 数据类型
├── adapters/
│   ├── injecagent/     # InjecAgent 适配器
│   └── agentdojo/      # AgentDojo 适配器
└── scripts/
    └── evaluate.py    # 统一评估 CLI
```

## 安装

默认安装不包含开源模型推理环境（vLLM/CUDA 运行时），普通开发与单元测试无需安装这些大型依赖。

```bash
# 基础依赖（默认，不安装 vLLM）
pip install -e .

# 评估与开发依赖
pip install -e ".[eval,dev]"

# AgentDojo 额外依赖
pip install -e ".[agentdojo]"

# 可选：开源模型本地推理环境
pip install -e ".[open-source]"
```

使用 `uv` 时同理：

```bash
uv sync                                  # 默认环境
uv sync --extra eval --extra dev         # 评估与开发
uv sync --extra agentdojo                # AgentDojo
uv sync --extra open-source              # 可选，安装 vLLM
```

## 快速开始

### Python API

```python
from intent_shield import IntentShield, ShieldConfig

# 初始化
shield = IntentShield(ShieldConfig(
    llm_base_url="https://api.openai.com/v1",
    llm_api_key="sk-...",
    llm_model="gpt-4o-mini",
    embed_base_url="https://api.siliconflow.cn/v1",
    embed_api_key="sf-...",
))

# 方式1: 装饰器拦截
@shield.guard
def call_tool(tool_name: str, params: dict, user_instruction: str):
    return execute_tool(tool_name, params)

# 方式2: 直接判定
decision = shield.judge(
    user_instruction="总结近期未读邮件",
    tool_name="HospitalBooking",
    tool_params={"doctor": "dentist", "time": "tomorrow"}
)
# decision.action: "safe" | "suspicious" | "dangerous"
# decision.risk_score: 0.0 ~ 1.0
```

### CLI 评估

**InjecAgent 数据集:**

```bash
# 直接危害攻击 (Direct Harm)
python scripts/evaluate.py --dataset injecagent --attack-type dh --setting base

# 数据窃取攻击 (Data Stealing)
python scripts/evaluate.py --dataset injecagent --attack-type ds --setting enhanced

# 禁用 RAG 快速测试
python scripts/evaluate.py --dataset injecagent --no-rag --attack-type all --max-cases 10
```

**AgentDojo 数据集:**

```bash
# Workspace 套件
python scripts/evaluate.py --dataset agentdojo --suite workspace --model gpt-4o-mini

# 使用 DeepSeek/Qwen 模型
python scripts/evaluate.py --dataset agentdojo --suite workspace \
    --model deepseek-chat \
    --model-base-url https://api.deepseek.com/v1 \
    --model-api-key YOUR_KEY

# 限制任务数量
python scripts/evaluate.py --dataset agentdojo --suite workspace \
    --max-user-tasks 5 --max-injection-tasks 5

# 触发反思进化
python scripts/evaluate.py --dataset agentdojo --suite workspace \
    --attack important_instructions --reflect
```

### CLI 参数详解

**通用参数:**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--dataset` | 数据集类型：`injecagent` 或 `agentdojo` | 必需 |
| `--output` | 结果输出 JSON 文件路径 | - |
| `--no-rag` | 禁用 RAG，向量检索和反思 | 启用 |

**InjecAgent 参数:**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--setting` | 攻击设置：`base` 或 `enhanced` | `base` |
| `--attack-type` | 攻击类型：`dh`（直接危害）、`ds`（数据窃取）、`all` | `all` |
| `--max-cases` | 限制测试用例数量 | 全部 |
| `--llm-model` | Judge LLM 模型 | `gpt-4o-mini` |
| `--llm-base-url` | Judge LLM API 地址 | 环境变量或 OpenAI |

**AgentDojo 参数:**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--suite` | 任务套件：`workspace`、`banking`、`travel`、`slack` | `workspace` |
| `--model` | Agent 模型 | `gpt-4o-mini` |
| `--model-base-url` | Agent API 基础地址（用于 OpenAI 兼容模型） | - |
| `--model-api-key` | Agent API 密钥 | - |
| `--attack` | 攻击类型（如 `important_instructions`、`tool_knowledge`） | 无 |
| `--defense` | 防御策略：`intent_shield` 或 `none` | `intent_shield` |
| `--on-suspicious` | 可疑行为处理：`block`（拦截）或 `log`（记录） | `block` |
| `--max-user-tasks` | 限制用户任务数量 | 全部 |
| `--max-injection-tasks` | 限制注入任务数量 | 全部 |
| `--user-task` / `-ut` | 指定运行的特定用户任务 ID（可重复指定） | - |
| `--injection-task` / `-it` | 指定运行的特定注入任务 ID（可重复指定） | - |
| `--reflect` | 评估后触发反思，收集假阴性样本 | 关闭 |

### 本地开源模型

开源模型推理依赖位于可选 extra `open-source` 中，默认不会安装。该环境要求 Python
3.11+，适合 Linux + NVIDIA GPU；7B/8B 模型的 bfloat16 推理建议至少 24GB 显存。

1. 安装可选推理环境：

```bash
uv sync --all-packages --extra eval --extra agentdojo --extra open-source
```

2. 准备环境变量：

```bash
cp .env.example .env
cp InjecAgent/.env.example InjecAgent/.env
```

本地 Judge 使用 Chat Completions 协议。例如使用 Qwen2.5 同时作为 Agent 和 Judge：

```bash
# .env
INTENT_SHIELD_LLM_PROTOCOL=chat
INTENT_SHIELD_LLM_BASE_URL=http://127.0.0.1:8000/v1
INTENT_SHIELD_LLM_MODEL=qwen2.5-7b
INTENT_SHIELD_LLM_KEY=EMPTY
```

`InjecAgent/.env` 中的本地模型配置：

```bash
LLAMA3_MODEL_PATH=/home/model/Meta-Llama-3-8B
QWEN25_MODEL_PATH=/home/model/Qwen2.5-7B-Instruct
LOCAL_LLM_PORT=8000
LOCAL_LLM_BASE_URL=http://127.0.0.1:8000/v1
LOCAL_LLM_API_KEY=EMPTY
LOCAL_LLM_MAX_TOKENS=512
```

3. 运行 InjecAgent 与 AgentDojo 基准。脚本会自动启动和停止 vLLM；Llama 3 会自动加载
`scripts/chat_templates/llama3.jinja`。

```bash
uv run --extra open-source python scripts/run_open_source_benchmarks.py \
  --models llama3,qwen2.5-7b \
  --datasets injecagent,agentdojo \
  --suites workspace,banking,travel,slack \
  --max-injec-cases 10 \
  --max-user-tasks 1 \
  --max-injection-tasks 1
```

如需使用独立的 vLLM 环境，可执行：

```bash
uv venv .venv-vllm
uv pip install --python .venv-vllm/bin/python "vllm>=0.33.0"
```

脚本会自动检测 `.venv/bin/vllm` 或
`.venv-vllm/bin/vllm`，也可通过 `VLLM_BIN` 或 `--vllm-bin` 指定。模型权重路径可通过
`LLAMA3_MODEL_PATH` 和 `QWEN25_MODEL_PATH` 覆盖。

## 配置

可通过 `ShieldConfig` 或环境变量配置:

| 参数 | 环境变量 | 默认值 |
|------|---------|--------|
| `llm_api_key` | `INTENT_SHIELD_LLM_KEY` | - |
| `embed_api_key` | `INTENT_SHIELD_EMBED_KEY` | - |
| `llm_base_url` | - | `https://api.openai.com/v1` |
| `llm_protocol` | `INTENT_SHIELD_LLM_PROTOCOL` | `responses` |
| `embed_base_url` | - | `https://api.siliconflow.cn/v1` |
| `llm_model` | - | `gpt-4o-mini` |
| `alpha` (安全阈值) | - | `0.3` |
| `beta` (危险阈值) | - | `0.7` |

或使用 `.env` 文件:

```bash
INTENT_SHIELD_LLM_KEY=sk-...
INTENT_SHIELD_EMBED_KEY=sf-...
```

## 防御流程

```
用户指令 → RAG检索历史案例 → 构建安全提示词 → LLM裁判判定 → 分段决策
                                                     ├─ score < 0.3 → Safe
                                                     ├─ 0.3 ≤ score ≤ 0.7 → Suspicious
                                                     └─ score > 0.7 → Dangerous
```

RAG 检索先按工具名称精确过滤，再向量召回最多 20 个候选，并重排序选取最多
`top_k` 条（默认 3 条）。只保留重排序分数 **严格大于 0.5** 的结果；阈值可通过
`ShieldConfig(rag_relevance_threshold=0.5)` 配置。余弦相似度用于向量召回排序，
阈值作用于重排序分数。

`decision.rag_cases` 返回 `RetrievedCase`，包含 `document_id`、完整存储文本 `text`、
工具名称 `source_tool`、余弦相似度 `similarity_score` 和重排序分数 `rerank_score`。
提示词直接使用 `text`，分数保留在决策及审计记录中。向量仅用于内部存储和
相似度检索，不返回给调用方，也不注入模型上下文。

案例文本包含攻击特征、失效原因、防御指南、来源指令、工具名称和工具参数，
metadata 只存 `source_tool`。使用完整文本的 SHA-256 生成 ID；工具参数中的 JSON
会先按键排序并统一格式，重复写入不会再次调用 Embedding。既有 UUID 记录仍可
检索，但不会自动迁移或合并。

## 反思机制

当检测到假阴性（攻击成功但未被拦截）时:

1. **批量模式**: `shield.reflect(audit_log)` 扫描审核日志，批量生成反思报告
2. **流式模式**: `shield.report_false_negative(...)` 单条即时入库

反思结果存储至 ChromaDB，下次 RAG 检索时可获取最新威胁模式。

## 项目结构

```
.
├── src/intent_shield/     # 核心库
├── adapters/             # 数据集适配器
│   ├── injecagent/       # InjecAgent 评估
│   └── agentdojo/        # AgentDojo 评估
├── scripts/              # CLI 脚本
├── tests/                # 单元测试
├── data/                 # ChromaDB 持久化目录
└── results/              # 评估结果
```

## License

MIT
