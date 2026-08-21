<div align="center">
<img src="pics/logo1.png" style="width: 20%;height: 10%">
<h1>[ICLR 2025] AgentSquare：在模块化设计空间中自动搜索大语言模型智能体</h1>
</div>
<div align="center">

![代码许可证](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)

</div>
<div align="center">
  🌐 <a href="https://tsinghua-fib-lab.github.io/AgentSquare_website">项目主页</a> |
  📃 <a href="https://arxiv.org/abs/2410.06153">论文</a>
</div>

# AgentSquare

本工程基于论文 [AgentSquare: Automatic LLM Agent Search in Modular Design Space](https://arxiv.org/abs/2410.06153) 的官方实现整理，包含源码、提示词、任务环境与模块搜索代码。当前发布版本重点保证 `测试方案-模板-new(2)-zty.docx` 中 AgentSquare 的 GAIA Level 1/2/3 评测可以从统一入口复现，并明确区分源码、受限数据、私密配置和运行产物。

<p float="left">
  <img src="pics/demo-v2.gif">
</p>

![框架概览](pics/intro.png)

## 项目结构

```text
AgentSquare/
├── environment.yaml              # 可复现的 Conda 环境 square
├── requirements.txt              # 全工程基础 Python 依赖
├── modules/                      # 四类模块的公共接口与参考实现
├── tasks/
│   └── gaia/                     # GAIA 数据、评测入口、任务模块与测试
│       ├── gaia_run_agentsquare.py
│       ├── validate_data.py
│       ├── requirements.txt
│       └── tests/
├── search/
│   ├── gaia/                     # GAIA 模块搜索、候选库与搜索输出
│   └── alfworld/                 # ALFWorld 搜索环境
└── cleanup_staging/              # 待清理文件清单与本地隔离载荷
```

`tasks/<环境>` 负责运行和评测，`search/<环境>` 负责 AgentSquare 模块搜索。GAIA 的正式评测入口只有 `tasks/gaia/gaia_run_agentsquare.py`；`search/gaia/agent_search.py` 会调用该入口评测候选组合，不维护另一套 GAIA 执行引擎。

## 复现范围

本 README 覆盖以下内容：

1. 从 `ztybuaa/kewei` 克隆 AgentSquare 子工程。
2. 创建测试方案指定的 Conda 环境 `square`。
3. 配置 DeepSeek/OpenAI-compatible 模型、网页搜索和页面读取密钥。
4. 准备并校验 GAIA validation/test 的 metadata 和附件。
5. 运行测试方案规定的 Level 1、Level 2、Level 3 配置。
6. 使用少量样本进行低成本冒烟测试和错误定位。
7. 读取输出、统计 exact-match 准确率，并恢复中断的模块搜索。

复现完整 165 题需要满足以下外部条件：

| 条件 | 要求 |
| --- | --- |
| 操作系统 | 推荐 Linux；代码以 Bash 和 Conda 工作流验证 |
| Python | 3.10，由 `environment.yaml` 固定 |
| Conda | Miniconda、Anaconda 或兼容实现 |
| 模型服务 | DeepSeek Chat 或兼容 OpenAI Chat Completions 的服务 |
| 网页检索 | 推荐配置 Serper；Jina 用于增强网页正文读取 |
| GAIA 数据 | 需要按 GAIA 数据许可自行获取 metadata 和附件 |
| 系统工具 | FFmpeg、Poppler、Tesseract，由 Conda 环境安装 |
| 网络与费用 | 完整测试会产生模型和搜索 API 请求、耗时与费用 |

GPU 不是文本题的硬性要求；音频处理首次运行可能下载 Whisper 权重，并受机器内存、磁盘和网络速度影响。

## 环境安装

测试方案指定的 Conda 环境名为 `square`。本机已有该环境时直接激活：

```bash
conda activate square
```

在新机器上从总仓库克隆并进入 AgentSquare 子工程：

```bash
git clone https://github.com/ztybuaa/kewei.git
cd kewei/AgentSquare
conda env create -f environment.yaml
conda activate square
test -f tasks/gaia/.env || cp tasks/gaia/.env.example tasks/gaia/.env
```

如果本机已经存在 `square`，不要重复创建，先确认解释器位置和版本：

```bash
conda activate square
which python
python --version
```

预期 Python 主版本为 3.10。若环境已经存在但依赖不完整，可在 AgentSquare 根目录执行：

```bash
python -m pip install -r requirements.txt
python -m pip install -r tasks/gaia/requirements.txt
```

`environment.yaml` 同时安装 FFmpeg、Poppler 和 Tesseract，以及根目录与 GAIA 任务的 Python 依赖。安装后可检查关键系统工具：

```bash
ffmpeg -version
pdftotext -v
tesseract --version
```

## 环境变量与密钥

编辑 `tasks/gaia/.env`，不要编辑或提交 `.env.example` 中的占位符作为真实密钥。入口会明确读取 `tasks/gaia/.env`。

| 变量 | 必需性 | 作用 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | 二选一必需 | DeepSeek 模型密钥 |
| `DEEPSEEK_BASE_URL` | DeepSeek 推荐 | 默认 `https://api.deepseek.com` |
| `OPENAI_API_KEY` | 二选一必需 | 其他 OpenAI-compatible 模型密钥 |
| `OPENAI_BASE_URL` | 视服务而定 | OpenAI-compatible API 地址 |
| `SERPER_API_KEY` | GAIA 网页题推荐 | Serper 搜索服务密钥 |
| `SERPER_API_URL` | 可选 | Serper API 地址 |
| `JINA_API_KEY` | 推荐 | 网页正文读取增强 |
| `GAIA_PROXY_URL` | 可选 | 显式设置本进程 HTTP(S) 代理；不可达时直接报错 |
| `GAIA_HTTP_PROXY` / `GAIA_HTTPS_PROXY` | 可选 | 工具请求代理 |
| `GAIA_BLOCKED_DOMAINS` | 可选 | 禁止访问的域名列表 |
| `GAIA_PYTHON_TIMEOUT` | 可选 | Python 工具执行超时秒数，模板默认 10 |
| `GITHUB_TOKEN` | 可选 | GitHub 内容读取工具的访问令牌 |

检查变量是否已填写时只输出布尔状态，不要打印密钥值：

```bash
python - <<'PY'
from dotenv import dotenv_values

values = dotenv_values("tasks/gaia/.env")
print("model:", bool(values.get("DEEPSEEK_API_KEY") or values.get("OPENAI_API_KEY")))
print("serper:", bool(values.get("SERPER_API_KEY")))
print("jina:", bool(values.get("JINA_API_KEY")))
PY
```

`.env` 已由 `.gitignore` 排除。公开仓库只保留 `tasks/gaia/.env.example`，任何真实密钥都不应进入提交、日志或截图。

## GAIA 数据准备

GAIA 数据不是普通源码，不能依赖 Git 仓库自动提供。取得 `gaia-benchmark/GAIA` 的访问权限和数据后，按以下结构放置：

```text
tasks/gaia/data/gaia/
├── validation/
│   ├── metadata.parquet
│   └── <validation 中 metadata 引用的附件>
└── test/
    ├── metadata.parquet
    └── <test 中 metadata 引用的附件>
```

运行器只读取每个 split 的 `metadata.parquet`，再依据 `Level` 列过滤 Level 1/2/3。附件必须保持 metadata 中 `file_name` 所引用的文件名，不要自行重命名或只复制 parquet。

正式调用模型前先执行零费用数据校验：

```bash
conda activate square
cd kewei/AgentSquare
python3 tasks/gaia/validate_data.py --split validation
python3 tasks/gaia/validate_data.py --split test
```

本工程验证过的计数为：

| Split | Level 1 | Level 2 | Level 3 | 总数 | 引用附件数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| validation | 53 | 86 | 26 | 165 | 38 |
| test | 93 | 159 | 49 | 301 | 71 |

如果计数或附件检查不通过，应先修复数据目录，不能通过修改评测代码绕过缺失数据。

## 按测试方案运行 GAIA

测试方案 `测试方案-模板-new(2)-zty.docx` 的 AgentSquare 部分使用 GAIA validation 集：Level 1/2/3 分别应有 53、86、26 道题。首先在仓库根目录校验本地数据：

```bash
conda activate square
python3 tasks/gaia/validate_data.py --split validation
cd tasks/gaia
```

Level 1 使用 GAIA + ReAct + IO + DILU：

```bash
python3 gaia_run_agentsquare.py --model deepseek-chat --split validation --subset 2023_level1 --planning gaia --reasoning react --tooluse io --memory dilu --max_steps 25 --concurrency 1
```

也可以使用便于阅读的多行形式：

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

Level 2 使用 GAIA + SelfRefine + Former + Voyager：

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

Level 3 与 Level 2 配置相同，只将 `--subset` 改为 `2023_level3`。推荐直接复制上面的单行命令；多行形式要求 `\` 位于行末。程序现在也兼容测试方案正文中写在同一行的 `\ --model` 格式。

Level 3 完整单行命令：

```bash
python3 gaia_run_agentsquare.py --model deepseek-chat --split validation --subset 2023_level3 --planning gaia --reasoning selfrefine --tooluse former --memory voyager --max_steps 25 --concurrency 1
```

### 先做低成本冒烟测试

不要在环境和数据尚未验证时直接启动 165 题。先运行 Level 1 的第 0 题：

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
  --dataset_indices 0 \
  --concurrency 1
```

也可以用 `--max_samples 3` 从当前 Level 的开头测试三题。`--dataset_indices` 接受 `0-4` 或 `0,2,4`；索引是过滤到对应 Level 后的子集索引，不是原始 parquet 行号。

### 参数说明

| 参数 | 说明 |
| --- | --- |
| `--model` | 推理模型名；测试方案使用 `deepseek-chat` |
| `--split` | `validation` 或 `test` |
| `--subset` | `2023_level1`、`2023_level2`、`2023_level3` 或 `2023_all` |
| `--planning` | 规划模块：`none/io/deps/gaia` |
| `--reasoning` | 推理模块：`io/cot/cotsc/tot/react/selfrefine/dilu` |
| `--tooluse` | 工具选择模块：`none/io/former/anytool` |
| `--memory` | 记忆模块：`none/dilu/voyager/tp/generative/session` 等 |
| `--max_steps` | 每道题所有子任务合计允许的最大动作数 |
| `--max_samples` | 只运行过滤后子集开头的若干样本，适合冒烟测试 |
| `--dataset_indices` | 精确指定过滤后子集中的样本索引 |
| `--concurrency` | 题目并发数；有状态 memory 必须为 `1` |

未知模块名、无效索引、有状态 memory 与并发参数冲突都会直接报错，不会静默替换实验配置。

### 输出与准确率

运行结果写入 `tasks/gaia/results/`。测试方案记录的历史结果是 Level 1/2/3 分别答对 23/27/6 题，合计 `56/165 = 34.0%`；该数字是方案中的既有记录，不是本仓库整理过程重新调用付费 API 得到的新结果。数据布局、参数语义、调用链和结果格式详见 [GAIA 使用说明](tasks/gaia/README.md)。

输出文件名包含模型、子集、四模块配置和时间戳：

```text
tasks/gaia/results/gaia_agentsquare_<model>_<subset>_P<planning>_R<reasoning>_T<tooluse>_M<memory>_<timestamp>.json
```

主要字段包括：

| 字段 | 说明 |
| --- | --- |
| `config` | 模型、split、subset、四模块、步数和并发配置 |
| `total` / `correct` / `accuracy` | 总题数、正确数和当前运行准确率 |
| `results` | 每道题的完整结果列表 |
| `prediction` / `ground_truth` | 预测答案和标准答案 |
| `trace` / `full_trajectory` | 推理、动作、工具调用和观测轨迹 |
| `sub_tasks` | Planning 模块生成的子任务 |

测试方案指标采用规范化 exact match：答案转为小写、去除首尾空白并合并连续空格后必须完全一致。代码不会为个别题目设置答案别名、数值倍率或事后规则。

## 运行 GAIA 模块搜索

GAIA 搜索代码位于根目录 `search/gaia`，可从仓库根目录执行：

```bash
python3 search/gaia/agent_search.py \
  --iterations 5 \
  --samples 10 \
  --subset 2023_level1 \
  --max_steps 25
```

搜索过程会演化 planning、reasoning、tooluse、memory 模块，重组候选配置，并调用 `tasks/gaia/gaia_run_agentsquare.py` 实测。候选模块库保存在 `search/gaia/*_modules.json`，搜索状态写入 `search/gaia/agent_search_output/`，演化记录写入 `search/gaia/output_*.jsonl`；运行产物均已加入 `.gitignore`。

常用搜索参数：

| 参数 | 说明 |
| --- | --- |
| `--iterations` | 搜索迭代次数 |
| `--samples` | 每个候选配置实际评测的题数 |
| `--start_index` | 从过滤后的第几个样本开始 |
| `--resume` | 从 `agent_search_output/final_results.json` 恢复最佳组合 |
| `--indices` | 指定题号，例如 `4,6,9,16` |
| `--question_type` | 按 Text-Math、File-PDF、MM-Image 等题型搜索 |
| `--init_*` | 显式指定四类初始模块 |

按题型搜索示例：

```bash
python3 search/gaia/agent_search.py \
  --iterations 2 \
  --subset 2023_level1 \
  --question_type Text-Math \
  --max_steps 25
```

模块搜索会产生多轮真实模型调用，并动态把生成模块临时写入 `tasks/gaia/gaia_*_modules.py` 测试；正常结束后测试类会被清理。搜索中断后应先检查这些文件末尾是否残留 `*Test` 类，再使用 `--resume`。

## 无 API 验证

以下检查不会调用付费模型，适合安装后立即执行：

```bash
conda activate square
cd kewei/AgentSquare

# 校验 GAIA 数据和附件
python3 tasks/gaia/validate_data.py --split validation

# 验证核心调用链、测试方案配置、模块映射和搜索目录
python3 -m unittest discover -s tasks/gaia/tests -v

# 验证两个命令行入口
python3 tasks/gaia/gaia_run_agentsquare.py --help
python3 search/gaia/agent_search.py --help

# 验证保留脚本的 Shell 语法
bash -n tasks/gaia/run_test_combos.sh
```

当前发布版本的预期单元测试结果是 8 项全部通过。完整模型能力仍必须通过少量真实样本冒烟测试确认，因为外部 API、网页状态和附件格式无法由离线单元测试覆盖。

## 常见问题

### `unrecognized arguments:  --model ...`

原因通常是从 Word 测试方案复制了同一行的 `\ --model`。标准写法要么完全不使用反斜杠的单行命令，要么把 `\` 放在每一行末尾。本入口已经兼容测试方案格式，并会输出：

```text
[CLI] 已兼容测试方案中的 `\ --参数` 单行格式。
```

### `GAIA parquet not found`

确认当前仓库中存在：

```text
tasks/gaia/data/gaia/validation/metadata.parquet
```

随后从 AgentSquare 根目录运行 `validate_data.py`。不要把数据放到总仓库的 `ScopeAgent/` 或 `AgentSquare/data/`。

### `No API key found`

确认文件名是 `tasks/gaia/.env`，而不是 `.env.txt`；至少填写 `DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY`。密钥值外侧通常不需要额外引号。

### 搜索工具不可用或网页内容为空

检查 `SERPER_API_KEY` 和 `JINA_API_KEY`，再确认代理变量是否正确。只有显式设置 `GAIA_PROXY_URL` 时主进程才会覆盖 HTTP(S) 代理；配置了不可达代理时程序会直接报错。

### 附件解析失败

先确认 metadata 引用的附件确实存在，再检查 `ffmpeg`、`pdftotext`、`tesseract` 是否能从当前 `square` 环境找到。音频模型首次运行还需要下载权重。

### memory 与 concurrency 冲突

测试方案使用的 DILU/Voyager 是有状态 memory，为保证题目顺序和写入确定性，必须使用 `--concurrency 1`。需要并发时选择 `--memory none`，并明确记录这是不同实验配置。

### API 限流、超时或费用过高

先使用 `--dataset_indices 0` 和 `--concurrency 1`。确认单题完整成功后，再逐步扩大样本数。不要用并发提高速度来掩盖服务端限流或不稳定。

## 可复现性记录建议

每次正式实验至少保存以下信息：

- 当前 Git commit SHA：`git rev-parse HEAD`。
- Conda 环境导出：`conda env export -n square --no-builds > square-lock.yaml`。
- 三个 Level 的完整命令和开始/结束时间。
- 模型服务的实际模型版本，而不只是别名 `deepseek-chat`。
- GAIA split、样本数、附件校验结果。
- 输出 JSON 中的 `config`、原始轨迹和错误记录。
- 外部搜索服务、代理设置和失败重试情况。

`square-lock.yaml` 可能包含本机路径，公开前需要人工检查；它用于记录一次实验，不替代仓库内跨机器使用的 `environment.yaml`。

## 其他任务

### ALFWorld 演示

先按 [ALFWorld](https://github.com/alfworld/alfworld) 的说明准备数据，再执行：

```bash
export ALFWORLD_DATA=<你的路径>/AgentSquare/tasks/alfworld
cd tasks/alfworld
sh run.sh
```

也可以直接组合模块：

```bash
python3 alfworld_run.py \
  --planning deps \
  --reasoning cot \
  --tooluse none \
  --memory dilu \
  --model gpt-3.5-turbo-0125
```

### WebShop、M3ToolEval 与 SciWorld

这些任务保留原工程入口：

```bash
cd tasks/webshop && sh run.sh
cd tasks/m3tooleval && sh run.sh
```

WebShop 需先安装并启动 [WebShop](https://github.com/princeton-nlp/WebShop) 环境；SciWorld 需按 `tasks/sciworld/agentboard` 中的配置准备 AgentBoard 环境。

## 新模块与新任务

四类模块的输入输出约定见 [模块接口说明](modules/README.md)，新增模块的验证流程见 [新模块测试说明](modules/test_new_modules.md)。新增任务时可参考 `tasks/alfworld/workflow.py`，把任务环境接入 planning、reasoning、tooluse、memory 四模块接口。

## 清理与恢复

源码、运行数据和生成产物已分开。确认不属于当前核心调用链的旧入口、重复模块、缓存和历史运行产物没有永久删除，而是按原相对路径迁入 `cleanup_staging/files/2026-08-21/`。完整位置、判定依据和恢复方法见 [待清理清单](cleanup_staging/MANIFEST.md)。

## 更新记录

- [x] 2024-11-07：提供 AgentSquare 演示。
- [x] 2024-10-10：发布源码与搜索得到的新模块。
- [x] 2024-10-08：发布完整论文。

## 引用

如果 AgentSquare 对你的工作有帮助，请引用论文。问题可发送至 fenglixu@tsinghua.edu.cn，或在仓库提交 issue。

```bibtex
@article{shang2024agentsquare,
  title={AgentSquare: Automatic LLM Agent Search in Modular Design Space},
  author={Shang, Yu and Li, Yu and Zhao, Keyu and Ma, Likai and Liu, Jiahe and Xu, Fengli and Li, Yong},
  journal={arXiv preprint arXiv:2410.06153},
  year={2024}
}
```
