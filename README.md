# GAIA 多智能体测试工程合集

本仓库集中保存测试方案中的三个 GAIA 智能体工程，并让它们保持独立的源码、环境、密钥、数据和输出目录。根目录只负责工程导航，不把三个项目强行安装到同一个 Python 环境中。

## 仓库结构

```text
kewei/
├── README.md
├── GPTSwarm/         # GPTSwarm 完整源码及 GAIA 复现环境
├── AgentSquare/      # AgentSquare 完整工程及 GAIA 复现环境
└── ScopeAgent/       # SCOPE-Agent 完整工程及 GAIA 复现环境
```

| 工程 | Conda 环境 | GAIA 入口 | 详细文档 |
| --- | --- | --- | --- |
| GPTSwarm | `swarm` | `GPTSwarm/experiments/run_gaia.py` | [GPTSwarm/README.md](GPTSwarm/README.md) |
| AgentSquare | `square` | `AgentSquare/tasks/gaia/gaia_run_agentsquare.py` | [AgentSquare/README.md](AgentSquare/README.md) |
| SCOPE-Agent | `oa` | `ScopeAgent/example/scopeagent_deep_research/run_gaia.py` | [ScopeAgent/README.md](ScopeAgent/README.md) |

## 克隆

```bash
git clone https://github.com/ztybuaa/kewei.git
cd kewei
```

仓库包含三个独立工程。请先选择需要复现的算法，再进入对应目录；不要在仓库根目录混装依赖。

## 复现 GPTSwarm

```bash
cd GPTSwarm
conda env create -f environment.yaml
conda activate swarm
test -f .env || cp .env.template .env
```

填写 `.env` 并按 [GPTSwarm 数据说明](GPTSwarm/datasets/gaia/README.md) 准备 GAIA validation JSON 与附件。先确认入口：

```bash
python experiments/run_gaia.py --help
```

测试方案 Level 1 命令：

```bash
python experiments/run_gaia.py --llm deepseek-chat --dataset_json datasets/gaia/level_1_val.json --dataset_files datasets/gaia/val_files --concurrency 2 --method swarm --swarm_size 3 --strategy SelectBest
```

Level 2/3、密钥变量、输出结构和复现边界见 [GPTSwarm 完整复现说明](GPTSwarm/README.md)。

## 复现 AgentSquare

```bash
cd AgentSquare
conda env create -f environment.yaml
conda activate square
test -f tasks/gaia/.env || cp tasks/gaia/.env.example tasks/gaia/.env
```

填写本机 `tasks/gaia/.env` 并准备 GAIA 数据后，先执行：

```bash
python3 tasks/gaia/validate_data.py --split validation
python3 -m unittest discover -s tasks/gaia/tests -v
```

测试方案 Level 1 命令：

```bash
cd tasks/gaia
python3 gaia_run_agentsquare.py --model deepseek-chat --split validation --subset 2023_level1 --planning gaia --reasoning react --tooluse io --memory dilu --max_steps 25 --concurrency 1
```

Level 2/3、密钥变量、数据布局、输出格式、模块搜索和故障排查见 [AgentSquare 完整复现说明](AgentSquare/README.md)。

## 复现 SCOPE-Agent

```bash
cd ScopeAgent
conda env create -f environment.yml
conda activate oa
test -f .env || cp .env_template .env
```

测试入口位于：

```bash
cd example/scopeagent_deep_research
python -u run_gaia.py --help
```

完整的 Level 1/2/3 参数、数据目录、输出 JSONL 和评分方法见 [SCOPE-Agent 完整复现说明](ScopeAgent/README.md)。

## 数据与密钥边界

三个工程都需要调用外部模型和搜索服务，并且 GAIA 数据受其数据许可约束，因此以下内容不会随 Git 仓库发布：

- 任何 `.env`、API key、token 或本地代理凭据；
- GAIA parquet、附件和下载缓存；
- 模型权重、向量数据库、运行日志和临时文件；
- GPTSwarm 的 `result/`；
- AgentSquare 的 `results/` 与模块搜索运行状态；
- SCOPE-Agent 的 `output/` JSONL。

模板文件会保留变量名：GPTSwarm 使用 `.env.template`，AgentSquare 使用 `tasks/gaia/.env.example`，SCOPE-Agent 使用 `.env_template`。不得把真实密钥提交到 GitHub。

## 测试方案历史结果

下表只记录测试方案中的既有结果，不代表本次仓库重组重新调用付费 API 得到的新结果：

| 方法 | Level 1 | Level 2 | Level 3 | 总计 |
| --- | ---: | ---: | ---: | ---: |
| GPTSwarm | 23/53 | 27/86 | 3/26 | 53/165（32.1%） |
| AgentSquare | 23/53 | 27/86 | 6/26 | 56/165（34.0%） |
| SCOPE-Agent | 43/53 | 57/86 | 13/26 | 113/165（68.5%） |

完整复现前，建议每个工程先用单题、并发数 1 进行冒烟测试，确认模型、搜索、附件和输出链路均正常后再启动全量实验。

## 目录维护原则

- 三个工程独立维护依赖，不共享 `.env`、Conda 环境或输出目录。
- 根 README 只提供导航；算法细节以各自子目录 README 为准。
- 源码和可复现配置提交到 Git；受限数据、密钥和可再生成产物保持在本机。
- 新增算法时，在仓库根目录创建与 `GPTSwarm/`、`ScopeAgent/`、`AgentSquare/` 同级的独立目录。
