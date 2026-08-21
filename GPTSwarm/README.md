[![Page](https://img.shields.io/badge/Project-Page-lightgreen.svg)](https://gptswarm.org)
[![arXiv](https://img.shields.io/badge/arXiv-Paper-gold.svg)](https://arxiv.org/abs/2402.16823)
[![License](https://img.shields.io/badge/License-MIT-orange.svg)](https://github.com/metauto-ai/GPTSwarm/blob/main/LICENSE)
[![Issues](https://img.shields.io/github/issues/metauto-ai/GPTSwarm?color=00afaa)](https://github.com/metauto-ai/gptswarm/issues)
[![Coverage Status](https://coveralls.io/repos/github/metauto-ai/GPTSwarm/badge.svg?branch=main)](https://coveralls.io/github/metauto-ai/GPTSwarm?branch=main)

<p align="left">
<a href=""><img src="swarm/utils/assets/logo.png" alt="GPTSwarm" width="430px"></a>
</p>

# GPTSwarm

GPTSwarm 是一个基于图结构的 LLM 多智能体框架。工程把一个智能体拆成若干可复用节点，例如生成检索线索、读取文件、联网搜索、汇总证据和产出最终答案；多个智能体又可以组合成一个 swarm，由最终决策节点在候选答案中选择或合并结果。

这个仓库当前最直接的用途是跑 GAIA 风格的通用问答评测：给定题目、可选附件和标准答案，系统会让 `ToolTOT` 智能体自动拆解问题，读取本地文件，检索网页，合并证据，输出 `FINAL ANSWER`，再按 GAIA scorer 统计是否答对。

<img src="assets/gpt_swarm.png" alt="GPTSwarm framework" width="799">

## 核心能力

- 图式智能体：每个 agent 是一个有向图，节点负责具体操作，边决定信息如何流动。
- 工具增强问答：GAIA agent 支持文件读取、网页搜索、网页内容抓取和最终答案规范化。
- 多智能体集成：可以运行单个 `ToolTOT`，也可以运行多个 `ToolTOT` 组成的 swarm。
- 答案合并策略：支持 `OutputsAsReferences`、`MajorityVote`、`RandomChoice`、`SelfConsistency`、`SelectBest`。
- 实验记录：运行时会写出逐题结果、累计准确率、耗时、token 与成本日志。

## 工程结构

| 路径 | 作用 |
| --- | --- |
| [swarm/graph](swarm/graph) | 图、节点、复合图和 swarm 执行逻辑 |
| [swarm/environment/agents](swarm/environment/agents) | 各类 agent 定义，GAIA 主要使用 `ToolTOT` |
| [swarm/environment/operations](swarm/environment/operations) | `GenerateQuery`、`FileAnalyse`、`WebSearch`、`CombineAnswer`、`FinalDecision` 等操作节点 |
| [swarm/environment/prompt](swarm/environment/prompt) | 不同任务域的 prompt 模板，GAIA 约束最终答案格式 |
| [swarm/environment/tools](swarm/environment/tools) | 文件读取、网页搜索、代码执行等工具 |
| [swarm/llm](swarm/llm) | OpenAI-compatible LLM 调用、异步调用和成本统计 |
| [experiments](experiments) | GAIA、MMLU、HumanEval、Crosswords 等实验入口 |
| [datasets](datasets) | 示例数据和 GAIA/MMLU/HumanEval/Crosswords 数据目录 |
| [result](result) | 实验输出结果和日志 |

<img src="assets/swarm_vis.png" alt="Graph visualization" width="800">

## 安装

推荐使用 Conda 和 Python 3.10。根目录的 `environment.yaml` 是标准环境入口，Python 依赖统一由 `pyproject.toml` 管理，避免在多个依赖文件中重复维护版本。

```bash
git clone https://github.com/metauto-ai/GPTSwarm.git
cd GPTSwarm

conda env create -f environment.yaml
conda activate swarm
```

`environment.yaml` 会以 editable 模式安装当前仓库，因此修改源码后不需要重复安装。已有同名环境时执行：

```bash
conda env update -n swarm -f environment.yaml --prune
conda activate swarm
```

安装完成后可先确认入口和参数：

```bash
python --version
python experiments/run_gaia.py --help
```

## 环境变量

复制模板并填写密钥：

```bash
cp .env.template .env
```

`.env` 支持以下配置：

```dotenv
OPENAI_API_KEY=""
OPENAI_BASE_URL=""
SEARCHAPI_API_KEY=""
GOOGLE_CSE_ID=""
GOOGLE_API_KEY=""
BING_API_KEY=""
JINA_API_KEY=""
```

说明：

- `OPENAI_API_KEY`：OpenAI 或 OpenAI-compatible 模型服务的 API key。
- `OPENAI_BASE_URL`：`deepseek-chat` 对应服务商提供的 OpenAI-compatible API 地址；使用其他模型服务时填写其兼容地址。
- `BING_API_KEY` / `SEARCHAPI_API_KEY` / `GOOGLE_API_KEY`：网页搜索使用。当前优先级是 Bing、`SEARCHAPI_API_KEY`、Google。
- `GOOGLE_CSE_ID`：使用 Google Custom Search 时需要。
- `JINA_API_KEY`：可选，用于通过 Jina Reader 抓取搜索结果页面正文。

运行测试方案中的 `deepseek-chat` GAIA 实验需要有效的 `OPENAI_API_KEY`、`OPENAI_BASE_URL`，并至少配置一种搜索服务；只配置 Google 时还必须填写 `GOOGLE_CSE_ID`。脚本会在实验开始前检查这些配置。`.env` 已被 Git 忽略，不要把真实密钥写进 README、`environment.yaml` 或提交记录。

## 运行 GAIA

在仓库根目录执行测试方案中的基准命令。该命令使用 `deepseek-chat`，读取 GAIA level 1 验证集，以 2 个并发任务运行 3 个 `ToolTOT` agent 组成的 swarm，并由 `SelectBest` 从 3 个候选答案中选择最终答案：

```bash
python experiments/run_gaia.py \
  --llm deepseek-chat \
  --dataset_json datasets/gaia/level_1_val.json \
  --dataset_files datasets/gaia/val_files \
  --concurrency 2 \
  --method swarm \
  --swarm_size 3 \
  --strategy SelectBest
```

三个验证子集共 165 题。测试 level 2 或 level 3 时只修改 `--dataset_json`，其他参数保持一致：

| 子集 | 样本数 | `--dataset_json` |
| --- | ---: | --- |
| level 1 | 53 | `datasets/gaia/level_1_val.json` |
| level 2 | 86 | `datasets/gaia/level_2_val.json` |
| level 3 | 26 | `datasets/gaia/level_3_val.json` |

脚本会在发起模型请求前检查数据 JSON 的结构和所有被引用的附件。路径错误、附件缺失、并发数非法或策略名非法都会直接报错，不会静默运行空数据集。

### GAIA 执行流程

1. `run_gaia.py` 从 `--dataset_json` 读取题目列表。
2. 对每道题组装输入：`Question`、`file_name` 对应的本地附件、`Final answer` 标准答案。
3. `ToolTOT` 先用 `GenerateQuery` 分析需要找什么信息。
4. `FileAnalyse` 读取 PDF、图片、表格、文本、音频等附件，`WebSearch` 生成关键词并检索网页。
5. `CombineAnswer` 汇总文件和网页证据，输出候选答案。
6. swarm 模式下会重复运行多个 `ToolTOT`，再由 `FinalDecision` 按 `--strategy` 产出最终答案。
7. 脚本抽取 `FINAL ANSWER:` 后面的内容，并用 GAIA scorer 与标准答案比较。

### 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--llm` | `gpt-4-1106-preview` | 模型名，会传给 OpenAI-compatible Chat Completions API |
| `--dataset_json` | `datasets/gaia/level_1_val.json` | GAIA 题目 JSON |
| `--dataset_files` | `datasets/gaia/val_files` | 附件目录 |
| `--concurrency` | `1` | 并发处理的题目数 |
| `--method` | `single` | `single` 运行一个 `ToolTOT`，`swarm` 运行多个 agent |
| `--swarm_size` | `3` | swarm 模式下的 agent 数量 |
| `--strategy` | `SelectBest` | 最终答案合并策略 |
| `--result_file` | 自动生成 | 指定结果 JSON 输出位置 |
| `--config` | 空 | 从 YAML 覆盖命令行参数；未知字段会报错 |

## 输出结果

默认结果会写到：

```text
result/eval/ToolTOT_<llm>_<timestamp>.json
```

每条记录包含：

- `Question`：题目。
- `GT`：标准答案。
- `Attempt answer`：模型最终答案。
- `Solved`：是否答对。
- `Total solved` / `Total executed` / `Accuracy`：累计答对数、累计题数和累计准确率。
- `Time`：该题耗时。
- `Total Cost`：当前进程累计成本统计。

详细运行日志会写到：

```text
result/GAIA/logs/log_<timestamp>.txt
```

结果文件会在每道题完成后原子更新；即使实验中途终止，已经完成的样本仍可读取。为便于第三方复核，建议每轮同时记录代码提交、环境与服务信息：

```bash
git rev-parse HEAD
python --version
python -m pip freeze > result/eval/pip-freeze.txt
```

还应随测试记录保存模型服务商、实际模型版本（若服务商提供）、运行日期、三个命令、结果 JSON 和日志。代码将生成温度设为 `0`，但远程模型版本和实时搜索结果仍可能变化，因此跨日期运行不保证逐题答案完全一致。

## 数据准备

仓库内包含 GAIA 三个验证 level 的 JSON 和对应附件。更多数据说明见 [datasets/gaia/README.md](datasets/gaia/README.md)。

常见路径：

```text
datasets/gaia/level_1_val.json
datasets/gaia/level_2_val.json
datasets/gaia/level_3_val.json
datasets/gaia/val_files/
datasets/gaia/test_files/
```

如果 JSON 中的 `file_name` 非空，脚本会在 `--dataset_files` 下寻找同名附件。

## 代码示例

直接在代码中构造一个 GAIA swarm：

```python
from swarm.graph.swarm import Swarm
from swarm.environment.operations.final_decision import MergingStrategy

swarm = Swarm(
    ["ToolTOT", "ToolTOT", "ToolTOT"],
    "gaia",
    model_name="deepseek-chat",
    final_node_class="FinalDecision",
    final_node_kwargs={"strategy": MergingStrategy.SelectBest},
)

answer = swarm.run({
    "task": "What is the capital of Jordan?",
    "files": [],
})
print(answer)
```

单个工具增强 agent：

```python
import asyncio
from swarm.environment.agents.gaia.tool_tot import ToolTOT

async def main():
    agent = ToolTOT(domain="gaia", model_name="deepseek-chat")
    answer = await agent.run({
        "task": "Answer the question using the attached file.",
        "files": ["datasets/demos/agi.txt"],
    })
    print(answer)

asyncio.run(main())
```

## 其他实验

```bash
PYTHONPATH=. python experiments/run_mmlu.py --mode=DirectAnswer
PYTHONPATH=. python experiments/run_mmlu.py --num-truthful-agents=3 --mode=FullConnectedSwarm
PYTHONPATH=. python experiments/run_mmlu.py --num-truthful-agents=3 --mode=RandomSwarm
PYTHONPATH=. python experiments/run_mmlu.py --num-truthful-agents=3 --mode=OptimizedSwarm

PYTHONPATH=. python experiments/run_crosswords.py
PYTHONPATH=. python experiments/run_humaneval.py --learn_demonstration True
```

## 开发与测试

```bash
pytest
```

开发说明见 [DEVELOPMENT.md](DEVELOPMENT.md)。

## 引用

如果这个工程对你的研究或实验有帮助，请引用原论文：

```bibtex
@inproceedings{zhugegptswarm,
  title={GPTSwarm: Language Agents as Optimizable Graphs},
  author={Zhuge, Mingchen and Wang, Wenyi and Kirsch, Louis and Faccio, Francesco and Khizbullin, Dmitrii and Schmidhuber, J{\"u}rgen},
  booktitle={Forty-first International Conference on Machine Learning}
}
```
