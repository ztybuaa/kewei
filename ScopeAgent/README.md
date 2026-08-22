# SCOPE-Agent GAIA 测试工程

本工程是一个面向 GAIA 基准测试的深度研究型智能体系统。它将开放域复杂问答拆成“规划、检索、附件理解、代码执行、反思修正、答案规整”几个可观测环节，由 manager agent 统一调度 search agent 和多模态工具完成推理，并把每道题的中间轨迹与最终答案保存为 JSONL，便于断点续跑、错误定位和准确率统计。

项目当前主要服务于 GAIA validation split 的 Level 1/2/3 自动化测试。测试方案中使用 DeepSeek Chat 作为主推理模型和搜索子智能体模型，开启子任务拆解、动态计划更新、反思、步骤摘要和长期记忆，在 165 道 GAIA validation 题目上统计最终准确率。

## 工程结构

| 路径 | 作用 |
| --- | --- |
| `src/scopeagent/` | SCOPE-Agent 核心框架，包含 agent、模型封装、工具接口、记忆、规划和执行流程 |
| `src/scopeagent/agents.py` | `CodeAgent`、`ToolCallingAgent` 等核心 agent 实现 |
| `src/scopeagent/memory.py` | 动作、规划、任务步骤和长期记忆相关结构 |
| `src/scopeagent/models.py` | OpenAI-compatible 模型客户端与本地/远程模型适配 |
| `example/scopeagent_deep_research/run_gaia.py` | GAIA 主测试入口，负责数据加载、agent 构建、并发调度、结果写入 |
| `example/scopeagent_deep_research/scripts/` | 搜索、网页读取、文件解析、音频/视觉理解、答案规整和评分工具 |
| `example/scopeagent_deep_research/requirements.txt` | GAIA 测试所需 Python 依赖锁定文件 |
| `environment.yml` | Conda 环境描述文件，基于 `requirements.txt` 构建可复现实验环境 |
| `.env_template` | 本地配置模板，只保留变量名，不包含任何真实密钥 |

## 发布版边界

本仓库保留 GAIA 主测试链路所需的核心代码和文档：`src/scopeagent/`、`run_gaia.py`、`scripts/`、`rag/`、`reflectors/`、依赖文件和配置模板。发布版不包含本地 GAIA 附件、实验输出、下载缓存、临时文件、TTS 入口、蒸馏数据、模型权重和检查点。

## 核心流程

`run_gaia.py` 的执行逻辑如下：

1. 从 `.env` 或系统环境变量加载 Hugging Face、模型服务、搜索服务和网页读取服务配置。
2. 通过 Hugging Face `gaia-benchmark/GAIA` 的 `2023_all` 配置读取 `validation` 或 `test` split。
3. 按 `--level` 过滤 Level 1/2/3，或通过 `--selected-tasks` 指定单题/多题调试。
4. 将题目和附件说明拼接成 augmented question；附件路径会映射到 `example/scopeagent_deep_research/data/gaia/<split>/`。
5. 构建 manager agent：负责任务规划、子任务拆解、代码执行、附件理解、反思和最终答案组织。
6. 构建 search agent：负责 Google 搜索、网页读取、历史页面检索和搜索结果整理。
7. manager agent 根据任务需要调用 search agent、文本检查、图像检查、音频检查和 Python 执行能力。
8. 使用 `scripts/reformulator.py` 将完整执行轨迹规整为 GAIA 需要的短答案。
9. 将每道题的结果追加写入 `output/<split>/<run_name>.jsonl`；再次使用同一 `run_name` 时会跳过已有 `task_id`，支持断点续跑。

## 环境安装

推荐使用 Conda 创建独立环境：

```bash
cd kewei/ScopeAgent
conda env create -f environment.yml
conda activate oa
```

如果已经存在测试方案中使用的 `oa` 环境，可以直接激活并补齐当前项目依赖：

```bash
cd kewei/ScopeAgent
conda activate oa
pip install -e .
pip install -r example/scopeagent_deep_research/requirements.txt
```

`environment.yml` 按实际测试时使用的 `oa` 环境整理：Conda 层保留 Python 3.12、`ffmpeg` 等系统级依赖，Python 包继续以 `requirements.txt` 为准，避免把本地绝对路径、旧 editable 安装或临时实验包写进复现文件。

如果国内网络访问 Hugging Face 不稳定，运行前可以设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 环境变量

复制模板并填写本地配置：

```bash
cd kewei/ScopeAgent
cp .env_template .env
```

需要关注的变量：

| 变量 | 作用 |
| --- | --- |
| `HF_TOKEN` | 读取 GAIA 数据集时使用的 Hugging Face token |
| `OPENAI_BASE_URL` | OpenAI-compatible 模型服务地址 |
| `OPENAI_API_KEY` | 模型服务鉴权 token |
| `OPENAI_MODEL_ID` | 可选；给验证、反思等内部组件复用的模型名 |
| `SERPER_API_KEY` | 推荐搜索后端，Google 搜索优先使用 Serper.dev |
| `SERP_API_KEY` | 备用搜索后端，未配置 Serper 时可走 SerpAPI |
| `SERPAPI_API_KEY` | 部分通用工具兼容的 SerpAPI 变量名 |
| `JINA_API_KEY` | 网页正文读取服务，可提升页面解析稳定性 |
| `BOCHA_API_KEY` | 可选搜索服务，当前 GAIA 主流程默认不依赖 |
| `HF_ENDPOINT` | Hugging Face 镜像地址，可选 |

`.env`、`.env.*` 和实验输出都不应提交到代码仓库；`.env_template` 只放占位符。

## 数据准备

脚本会从 Hugging Face 读取 GAIA metadata；带附件的题目需要本地存在对应文件。目录约定为：

```text
example/scopeagent_deep_research/data/gaia/
  validation/
    ...
  test/
    ...
```

当 GAIA 样本中存在 `file_name` 时，程序会把它转换为：

```text
data/gaia/<split>/<file_name>
```

因此运行命令需要在 `example/scopeagent_deep_research` 目录下执行，保证相对路径正确。

## 运行 GAIA 测试

测试方案中的 Level 1 命令如下：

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

参数含义：

| 参数 | 说明 |
| --- | --- |
| `--model_id` | manager agent 使用的模型 |
| `--model_id_search` | search agent 使用的模型 |
| `--split validation` | 使用 GAIA validation split |
| `--level 1` | 只测试 Level 1；可改为 `2`、`3` 或 `all` |
| `--concurrency 15` | 同时运行 15 道题，适合 API 额度充足的批量测试 |
| `--planning_interval 3` | 每 3 步触发一次规划更新 |
| `--max_steps 24` | 单题最多执行 24 步 |
| `--temperature 0` | 固定低随机性，提升复现实验稳定性 |
| `--reflection` | 开启执行反思 |
| `--subtask` | 开启子任务拆解 |
| `--dynamic_update_plan` | 运行中动态更新计划 |
| `--summary` | 对步骤记忆做摘要 |
| `--use_long_term_memory` | 启用长期记忆 |
| `--run_name` | 输出 JSONL 文件名 |

测试 Level 2/3 时只需要修改 `--level` 和 `--run_name`：

```bash
python -u run_gaia.py \
  --model_id deepseek-chat \
  --model_id_search deepseek-chat \
  --split validation \
  --level 2 \
  --concurrency 15 \
  --planning_interval 3 \
  --max_steps 24 \
  --temperature 0 \
  --reflection \
  --subtask \
  --dynamic_update_plan \
  --summary \
  --use_long_term_memory \
  --run_name level2_all_deepseek
```

```bash
python -u run_gaia.py \
  --model_id deepseek-chat \
  --model_id_search deepseek-chat \
  --split validation \
  --level 3 \
  --concurrency 15 \
  --planning_interval 3 \
  --max_steps 24 \
  --temperature 0 \
  --reflection \
  --subtask \
  --dynamic_update_plan \
  --summary \
  --use_long_term_memory \
  --run_name level3_all_deepseek
```

单题调试可以使用：

```bash
python -u run_gaia.py \
  --model_id deepseek-chat \
  --model_id_search deepseek-chat \
  --split validation \
  --level 1 \
  --selected-tasks 0 \
  --concurrency 1 \
  --planning_interval 3 \
  --max_steps 24 \
  --temperature 0 \
  --reflection \
  --subtask \
  --dynamic_update_plan \
  --summary \
  --use_long_term_memory \
  --run_name debug_level1_task0 \
  --debug
```

## 输出与统计

输出路径：

```text
example/scopeagent_deep_research/output/<split>/<run_name>.jsonl
```

每行对应一道题，主要字段包括：

| 字段 | 说明 |
| --- | --- |
| `task_id` | GAIA 样本 ID |
| `task` | Level 编号 |
| `question` | 原始问题 |
| `augmented_question` | 拼接附件说明后的问题 |
| `prediction` | 模型最终答案 |
| `true_answer` | 标准答案 |
| `intermediate_steps` | 规划、动作、工具调用等轨迹 |
| `search_agent_actions` | 搜索子智能体的动作记录 |
| `agent_error` | 异常信息 |
| `timed_out` | 是否超时 |
| `task_runtime_seconds` | 单题运行耗时 |

可以用项目内置评分逻辑统计准确率：

```bash
cd kewei/ScopeAgent/example/scopeagent_deep_research

python - <<'PY'
import json
from scripts.gaia_scorer import question_scorer

path = "output/validation/level1_all_deepseek.jsonl"
total = 0
correct = 0

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        if row.get("prediction") is None:
            total += 1
            continue
        total += 1
        correct += int(question_scorer(str(row["prediction"]), str(row["true_answer"])))

print(f"{correct}/{total} = {correct / total:.2%}")
PY
```

测试方案中记录的 validation 结果如下：

| 子集 | 正确数 / 题数 | 准确率 |
| --- | ---: | ---: |
| Level 1 | 43 / 53 | 81.1% |
| Level 2 | 57 / 86 | 66.3% |
| Level 3 | 13 / 26 | 50.0% |
| 总计 | 113 / 165 | 68.5% |

## 复现建议

- 批量测试前先用 `--selected-tasks` 和 `--concurrency 1` 跑 1 到 3 道题，确认模型服务、搜索服务、Hugging Face 数据和附件路径都正常。
- `--concurrency 15` 会显著增加 API 并发请求量；如果出现限流或超时，先降到 `1` 到 `3`。
- Level 2/3 题目更依赖网页证据和附件理解，可以根据服务稳定性适当提高单题超时时间。
- 同一个 `run_name` 支持断点续跑；如果需要强制重跑，请删除对应 JSONL 或加 `--debug`。
- 输出 JSONL 中保留完整中间轨迹，适合排查错误答案来自搜索缺证据、附件解析失败、计划偏移还是答案规整失败。

## 发布清理

发布代码时只保留源码、配置模板、README、`environment.yml` 和 `requirements.txt`。以下内容属于本地数据、实验产物或敏感配置，不应进入仓库：

```text
.env
.env.*
output/
data/
downloads/
tmp/
temp_extract/
__pycache__/
*.jsonl
*.safetensors
*.pt
*.pth
*.bin
*.parquet
```
