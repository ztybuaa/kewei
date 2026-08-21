# AgentSquare GAIA

本目录是 AgentSquare 四模块框架的 GAIA 评测环境。唯一正式评测入口是 `gaia_run_agentsquare.py`；它组合 planning、reasoning、tooluse、memory 四类模块，支持网页检索、附件解析、代码执行、完整轨迹记录和模块搜索。

## 1. 可复现环境

测试方案使用 Conda 环境名 `square`。从仓库根目录创建：

```bash
conda env create -f environment.yaml
conda activate square
test -f tasks/gaia/.env || cp tasks/gaia/.env.example tasks/gaia/.env
```

在 `.env` 中至少配置模型密钥；文件已被 Git 忽略，不能提交。常用变量如下：

| 变量 | 用途 |
| --- | --- |
| `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` | OpenAI-compatible 模型密钥，至少一个 |
| `DEEPSEEK_BASE_URL` / `OPENAI_BASE_URL` | 模型 API 地址 |
| `SERPER_API_KEY` | `web_search` 使用的 Serper 密钥 |
| `JINA_API_KEY` | 页面读取增强，可选 |
| `GAIA_PROXY_URL` | 显式覆盖本进程 HTTP(S) 代理；配置但不可达时程序会报错 |
| `GAIA_HTTP_PROXY` / `GAIA_HTTPS_PROXY` | 工具请求代理，可选 |
| `GAIA_PYTHON_TIMEOUT` | Python 工具超时秒数 |

`environment.yaml` 同时安装系统级的 FFmpeg、Poppler 和 Tesseract，以及 `requirements.txt` 与 `tasks/gaia/requirements.txt` 中的 Python 依赖。音频模型首次使用时仍可能下载模型权重。

## 2. 数据准备与校验

从官方 `gaia-benchmark/GAIA` 数据源取得授权数据后，整理为：

```text
tasks/gaia/data/gaia/
├── validation/
│   ├── metadata.parquet
│   └── <validation attachments>
└── test/
    ├── metadata.parquet
    └── <test attachments>
```

代码只读取每个 split 的 `metadata.parquet`，并依据 `Level` 列过滤子集。正式运行前执行：

```bash
python3 tasks/gaia/validate_data.py --split validation
```

校验必须得到 validation 的 53/86/26 道 Level 1/2/3 样本，并检查 metadata 引用的附件是否存在。GAIA 数据属于运行数据，已从 Git 源码范围排除，但当前本机副本会保留，因为三条测试命令依赖它。

## 3. 测试方案中的三组命令

先进入任务目录：

```bash
cd tasks/gaia
```

Level 1：

推荐直接复制单行命令：

```bash
python3 gaia_run_agentsquare.py --model deepseek-chat --split validation --subset 2023_level1 --planning gaia --reasoning react --tooluse io --memory dilu --max_steps 25 --concurrency 1
```

等价的多行形式：

```bash
python3 gaia_run_agentsquare.py \
  --model deepseek-chat \
  --split validation \
  --subset 2023_level1 \
  --planning gaia \
  --reasoning react \
  --tooluse io \
  --memory dilu \
  --max_steps 25 \
  --concurrency 1
```

Level 2：

```bash
python3 gaia_run_agentsquare.py --model deepseek-chat --split validation --subset 2023_level2 --planning gaia --reasoning selfrefine --tooluse former --memory voyager --max_steps 25 --concurrency 1
```

```bash
python3 gaia_run_agentsquare.py \
  --model deepseek-chat \
  --split validation \
  --subset 2023_level2 \
  --planning gaia \
  --reasoning selfrefine \
  --tooluse former \
  --memory voyager \
  --max_steps 25 \
  --concurrency 1
```

Level 3 与 Level 2 的模块配置相同，只修改：

```bash
--subset 2023_level3
```

标准多行 Shell 命令要求反斜杠位于每一行末尾。为与测试方案的验收文本保持兼容，入口也会把同一行的 `\ --model` 正确识别为 `--model`；新命令仍推荐使用上面的单行形式。

## 4. 参数的实际语义

| 参数 | 实际行为 |
| --- | --- |
| `--planning` | 生成子任务计划；`gaia` 为 GAIA 专用规划器 |
| `--reasoning` | 根据题目、历史观测、memory 和 ToolUse 建议生成下一步动作 |
| `--tooluse` | 生成工具与输入建议，并显式注入 reasoning 上下文；实际工具调用仍由 reasoning 输出的 `TOOL/INPUT` 执行 |
| `--memory` | 在同一次顺序运行的题目之间检索和存储成功经验 |
| `--max_steps` | 每题所有子任务合计允许的最大动作数 |
| `--concurrency` | 并行题目数；有状态 memory 为保证确定性只允许 `1` |

未知模块名会直接报错，不会静默换成另一套配置。答案指标按测试方案采用小写、去首尾空白并合并空格后的 exact match；不会对特定题目设置别名或千倍换算。

## 5. 调用链

```text
gaia_run_agentsquare.py
├── gaia_module_map.py
│   ├── gaia_planning_modules.py
│   ├── gaia_reasoning_modules.py
│   ├── gaia_tooluse_modules.py
│   └── gaia_memory_modules.py
├── gaia_agent.py
├── workflow.py
├── gaia_env.py
├── gaia_tools.py
├── gaia_multimodal.py
└── gaia_utils.py
```

执行步骤是：加载 parquet 并按 level 过滤 → 构造四模块 Agent → 提取附件上下文 → 规划子任务 → ToolUse 推荐 → Reasoning 产生动作 → 环境执行工具或接收 `FINAL ANSWER` → 按 exact match 评测 → 保存完整轨迹。

## 6. 输出

结果写入运行时目录 `results/`：

```text
gaia_agentsquare_<model>_<subset>_P<planning>_R<reasoning>_T<tooluse>_M<memory>_<timestamp>.json
```

文件包含配置、总题数、正确数、准确率、每题预测、标准答案、动作轨迹和规划子任务。`results/` 已忽略；需要发布实验结果时应挑选并复制到单独的版本化实验目录，而不是把全部运行轨迹混在源码中。

## 7. 完整模块搜索

固定三组配置之外，项目仍保留 AgentSquare 的模块演化、重组和性能预测。搜索实现按全工程结构放在仓库根目录 `search/gaia/`，并调用本目录的正式评测入口：

```bash
cd ../..
python3 search/gaia/agent_search.py \
  --iterations 5 \
  --samples 10 \
  --subset 2023_level1 \
  --max_steps 25
```

四个模块候选库保存在 `search/gaia/*_modules.json`；本目录的 `gaia_question_classification.json` 支持按题型选择样本。`search/gaia/agent_search_output/` 与 `search/gaia/output_*.jsonl` 是可再生成的运行状态，不属于核心源码。

`run_test_combos.sh` 可用于人工对比八组现有模块组合，但会产生真实模型调用和费用，不是零成本单元测试。

## 8. 核心结构与待清理区

核心目录只保留当前运行链、配置模板、依赖文件、数据校验器和测试；搜索源码统一位于根目录 `search/gaia/`。旧入口、重复模块、缓存、历史结果及临时抓取文件已按原路径放入仓库根目录 `cleanup_staging/files/2026-08-21/`，完整位置和恢复方法见 [`../../cleanup_staging/MANIFEST.md`](../../cleanup_staging/MANIFEST.md)。

运行不依赖待清理目录。可用以下命令执行无需 API 的核心测试：

```bash
python3 -m unittest discover -s tasks/gaia/tests -v
```
