# ScopeAgent Deep Research

ScopeAgent Deep Research 是一个面向 GAIA 任务的深度研究型智能体工程。它围绕“复杂问题拆解、联网检索、多模态附件理解、代码执行、反思修正和最终答案规范化”构建，适合评测需要长链路推理和工具调用的通用问答任务。

本 README 只描述 `scopeagent` 主流程。工程的主要入口是 `run_gaia.py`：运行时加载 GAIA 数据集，按题目等级筛选任务，为每个问题构造一个 manager agent，并让它调用 search agent、文件检查工具、音频/图片/文档解析工具和 Python 代码能力完成解题。最终结果会以 JSONL 形式写入 `output/<split>/<run_name>.jsonl`。

## 核心能力

- GAIA 评测：支持 `validation` / `test` split，并可按 Level 1/2/3 过滤。
- 分层 agent：manager agent 负责任务规划、代码执行和最终作答；search agent 负责网页检索、网页读取和搜索结果整理。
- 多模态附件处理：支持 PDF、Word、PPT、Excel、CSV、XML、PDB、图片、音频、ZIP 等 GAIA 常见附件。
- 计划与反思：支持固定间隔规划、子任务拆解、动态更新计划、反思和执行记忆摘要。
- 长期记忆：可开启长程记忆，在多步推理中保留关键上下文。
- 并发执行：通过多进程并发处理多个 GAIA 样本，并对单题设置超时保护。
- 断点续跑：如果同一个 `run_name` 已经有输出，脚本会跳过已有 `task_id`。

## 目录结构

| 路径 | 作用 |
| --- | --- |
| `run_gaia.py` | GAIA 主运行脚本，负责数据加载、agent 构造、并发调度和结果写入 |
| `scripts/automodel.py` | 根据 `--model_id` 构造 OpenAI-compatible 模型客户端 |
| `scripts/searcher.py` | Google/Serper/SerpAPI 等搜索工具封装 |
| `scripts/async_web_crawler.py` | 网页读取、归档搜索和页面内容抓取 |
| `scripts/text_inspector_tool.py` | 文档、表格、PDB、XML、JSON-LD 等文本化解析 |
| `scripts/visual_inspector_tool.py` | 图片理解工具 |
| `scripts/audio_inspector_tool.py` | 音频转写与音频问答工具 |
| `scripts/reformulator.py` | 将 agent 轨迹压缩为 GAIA 格式最终答案 |
| `reflectors/` | 搜索反思模块 |
| `rag/` | 检索、向量化和存储相关组件 |
| `data/gaia/` | GAIA 附件和 metadata 本地目录 |
| `output/` | 运行结果输出目录 |

## 安装

推荐使用 Python 3.12；项目包本身要求 Python 3.10 及以上。

```bash
cd kewei/ScopeAgent
pip install -e ".[dev]"

cd example/scopeagent_deep_research
pip install -r requirements.txt
```

如果运行环境在国内网络，可以按需设置 Hugging Face 镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 环境变量

请通过 `.env` 或系统环境变量提供运行所需配置。`.env` 文件用于本地开发，不应提交到仓库。

示例：

```dotenv
HF_TOKEN=""

OPENAI_BASE_URL=""
OPENAI_API_KEY=""

SERPER_API_KEY=""
SERP_API_KEY=""
JINA_API_KEY=""

BOCHA_API_KEY=""
HF_ENDPOINT=""
```

说明：

- `HF_TOKEN`：用于登录 Hugging Face 并读取 GAIA 数据集。
- `OPENAI_BASE_URL` / `OPENAI_API_KEY`：主模型、搜索模型、答案重写、音频转写和部分视觉工具都会复用这组 OpenAI-compatible 配置。
- `SERPER_API_KEY`：推荐的 Google 搜索后端。配置后搜索工具会优先使用 Serper.dev。
- `SERP_API_KEY`：未配置 Serper 时可回退到 SerpAPI。
- `JINA_API_KEY`：网页正文读取使用，可提升页面抓取稳定性。
- `BOCHA_API_KEY`：可选搜索后端，目前主流程默认只启用 Google 搜索。
- `HF_ENDPOINT`：可选 Hugging Face 镜像地址。

## 运行 GAIA

下面的命令对应的是：用 `deepseek-chat` 同时作为 manager agent 和 search agent 的模型，在 GAIA validation split 的 Level 1 上并发运行 15 个任务；每 3 步重新规划一次，最多执行 24 步，温度为 0，并开启反思、子任务拆解、动态计划更新、记忆摘要和长期记忆。

```bash
cd kewei/ScopeAgent/example/scopeagent_deep_research

python -u run_gaia.py \
  --model_id deepseek-chat \
  --model_id_search deepseek-chat \
  --split validation \
  --level 1 \
  --concurrency 15 \
  --planning_interval 3 \
  --max_steps 24 \
  --temperature 0 \
  --reflection \
  --subtask \
  --dynamic_update_plan \
  --summary \
  --use_long_term_memory \
  --run_name level1_all_deepseek
```

## 执行流程

1. 读取运行环境中的配置变量。
2. 登录 Hugging Face，并加载 `gaia-benchmark/GAIA` 的 `2023_all` 配置。
3. 根据 `--split` 和 `--level` 过滤任务，并跳过输出文件中已有的 `task_id`。
4. 每道题会被包装成 augmented question；如果有附件，会先生成附件说明。
5. manager agent 负责规划、拆解、调用工具、执行代码和整合信息。
6. search agent 负责网页搜索、读取网页正文和返回可用证据。
7. 运行结束后，`scripts/reformulator.py` 会把完整轨迹重写为 GAIA 要求的最终短答案。
8. 结果逐行追加写入 JSONL 文件，异常和超时也会被记录成结构化结果。

## 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model_id` | `gpt-4.1` | manager agent 使用的模型 |
| `--model_id_search` | `gpt-4.1` | search agent 使用的模型 |
| `--split` | `validation` | GAIA 数据 split，可选 `validation` 或 `test` |
| `--level` | `all` | 任务等级，可选 `all`、`1`、`2`、`3` |
| `--concurrency` | `1` | 并发任务数 |
| `--planning_interval` | `1` | 每隔多少步触发一次规划 |
| `--max_steps` | `12` | 单个 agent 最大执行步数 |
| `--temperature` | 空 | 模型采样温度 |
| `--top_p` | 空 | 模型采样 top-p |
| `--reflection` | 关闭 | 开启 agent 反思 |
| `--search_tool_reflection` | 关闭 | 开启搜索 query 反思 |
| `--subtask` | 关闭 | 开启子任务拆解 |
| `--static_plan` | 关闭 | 使用静态计划 |
| `--dynamic_update_plan` | 关闭 | 运行过程中动态更新计划 |
| `--summary` | 关闭 | 对当前步骤记忆做摘要 |
| `--use_long_term_memory` | 关闭 | 使用长期记忆 |
| `--retrieve_key_memory` | 关闭 | 检索关键记忆 |
| `--selected-tasks` | 空 | 指定任务 index、task id，或包含 task id 的文本文件 |
| `--task-timeout-seconds` | `10800` | 单题超时时间，默认 3 小时 |
| `--run_name` | `init_run` | 输出文件名 |

## 输出结果

默认输出路径为：

```text
output/<split>/<run_name>.jsonl
```

以上面的命令为例，结果会写到：

```text
output/validation/level1_all_deepseek.jsonl
```

每一行是一道题的结果，主要字段包括：

- `agent_name`：实际调用的模型名。
- `question`：原始 GAIA 问题。
- `augmented_question`：加入附件说明后的完整问题。
- `prediction`：最终短答案。
- `true_answer`：标准答案。
- `intermediate_steps`：规划、动作、工具调用等中间轨迹。
- `parsing_error`：是否出现解析错误。
- `iteration_limit_exceeded`：是否触达步数上限。
- `agent_error`：异常信息。
- `timed_out`：是否超时。
- `task`：GAIA level。
- `task_id`：GAIA 样本 ID。
- `search_agent_actions`：搜索 agent 的动作记录。

## 数据准备

脚本会从 Hugging Face 读取 GAIA metadata，同时会把附件路径映射到本地目录：

```text
data/gaia/validation/
data/gaia/test/
```

目录中需要放置 GAIA 对应 split 的附件文件，例如 PDF、图片、音频、表格和 ZIP。常见结构如下：

```text
data/
  gaia/
    validation/
      metadata.parquet
      metadata.level1.parquet
      ...
    test/
      metadata.parquet
      metadata.level1.parquet
      ...
```

如果题目包含 `file_name`，脚本会将其转换为 `data/gaia/<split>/<file_name>`。

## 运行建议

- `--concurrency 15` 会同时启动多个进程，适合 API 额度充足的批量实验；如果接口限流明显，可以先降到 `1` 到 `3`。
- Level 2/3 通常需要更强的搜索、页面读取和附件理解能力，可以适当增大 `--max_steps`。
- 开启 `--summary` 和 `--use_long_term_memory` 后，长任务更稳定，但会增加额外模型调用。
- `--selected-tasks` 适合调试单题，例如 `--selected-tasks 0` 或 `--selected-tasks <task_id>`。
- 输出文件支持断点续跑；如果需要强制重跑，请删除对应 JSONL 或加 `--debug`。

## 发布与清理注意事项

这个目录里可能会产生实验结果、缓存、下载文件和本地数据。发布代码时建议只上传源码和文档，不上传以下内容：

```text
__pycache__/
output/
downloads/
tmp/
temp_extract/
data/gaia/
*.jsonl
*.safetensors
*.pt
*.bin
.env
```
