# 待清理清单（2026-08-21）

本目录用于隔离已经确认不属于核心源码的旧实现、缓存和运行产物。此次共迁移 42 个路径、1,674 个文件，载荷约 338 MB；没有执行永久删除。载荷按迁移当时的原仓库相对路径保存在 `cleanup_staging/files/2026-08-21/`，因此任意文件的原位置都可由移除此前缀直接得到。随后为恢复全工程的 `search/<环境>` 分层，保留的 GAIA 搜索源码从 `tasks/gaia/search/` 迁至 `search/gaia/`；下表中的旧搜索产物仍按其历史原位置记录。

例如：

```text
待清理位置：cleanup_staging/files/2026-08-21/tasks/gaia/gaia_run.py
原始位置：  tasks/gaia/gaia_run.py
```

`cleanup_staging/files/` 已加入 `.gitignore`。本机 `tasks/gaia/.env` 会被正式入口读取，因此保留在活动位置并由 `.gitignore` 保护；清理过程不读取、记录或展示其中的变量值。

## 旧版或重复实现

这些文件不在当前 `gaia_run_agentsquare.py` 调用链或模块搜索调用链中；旧 `gaia_run.py` 还依赖不存在的 `module_map.py`。`utils.py` 在迁移前已通过把 `gaia_tools.py` 的唯一隐式依赖统一到 `gaia_utils.py` 而解除引用。

| 原始位置 | 待清理位置 | 判定 |
| --- | --- | --- |
| `tasks/gaia/agent.py` | `cleanup_staging/files/2026-08-21/tasks/gaia/agent.py` | 旧 Agent 实现 |
| `tasks/gaia/gaia_engine.py` | `cleanup_staging/files/2026-08-21/tasks/gaia/gaia_engine.py` | 被替代的旧多步引擎，含题目特定逻辑 |
| `tasks/gaia/gaia_run.py` | `cleanup_staging/files/2026-08-21/tasks/gaia/gaia_run.py` | 断裂旧入口 |
| `tasks/gaia/gaia_run_enhanced.py` | `cleanup_staging/files/2026-08-21/tasks/gaia/gaia_run_enhanced.py` | 仅服务旧引擎 |
| `tasks/gaia/gaia_workflow.py` | `cleanup_staging/files/2026-08-21/tasks/gaia/gaia_workflow.py` | 被当前 `workflow.py` 替代 |
| `tasks/gaia/memory_modules.py` | `cleanup_staging/files/2026-08-21/tasks/gaia/memory_modules.py` | 重复通用名模块 |
| `tasks/gaia/planning_modules.py` | `cleanup_staging/files/2026-08-21/tasks/gaia/planning_modules.py` | 重复通用名模块 |
| `tasks/gaia/reasoning_modules.py` | `cleanup_staging/files/2026-08-21/tasks/gaia/reasoning_modules.py` | 重复通用名模块 |
| `tasks/gaia/tooluse_modules.py` | `cleanup_staging/files/2026-08-21/tasks/gaia/tooluse_modules.py` | 重复通用名模块 |
| `tasks/gaia/utils.py` | `cleanup_staging/files/2026-08-21/tasks/gaia/utils.py` | 重复 LLM 客户端封装 |
| `tasks/gaia/run.sh` | `cleanup_staging/files/2026-08-21/tasks/gaia/run.sh` | 调用旧入口的脚本 |
| `tasks/gaia/question_classification.json` | `cleanup_staging/files/2026-08-21/tasks/gaia/question_classification.json` | 无引用的旧分类副本；搜索使用 `gaia_question_classification.json` |
| `tasks/gaia/prompts/` | `cleanup_staging/files/2026-08-21/tasks/gaia/prompts/` | 仅被旧 `gaia_engine.py` 使用 |

## GAIA 运行产物

| 原始位置 | 待清理位置 | 判定 |
| --- | --- | --- |
| `tasks/gaia/__pycache__/` | `cleanup_staging/files/2026-08-21/tasks/gaia/__pycache__/` | Python 字节码缓存 |
| `tasks/gaia/search/__pycache__/` | `cleanup_staging/files/2026-08-21/tasks/gaia/search/__pycache__/` | Python 字节码缓存 |
| `search/gaia/__pycache__/` | `cleanup_staging/files/2026-08-21/search/gaia/__pycache__/` | 迁移后验证生成的 Python 字节码缓存 |
| `tasks/gaia/results/` | `cleanup_staging/files/2026-08-21/tasks/gaia/results/` | 11 个历史实验结果，作为实验归档保留 |
| `tasks/gaia/hf_cache/` | `cleanup_staging/files/2026-08-21/tasks/gaia/hf_cache/` | Hugging Face 可再生成缓存 |
| `tasks/gaia/db/` | `cleanup_staging/files/2026-08-21/tasks/gaia/db/` | 旧 Chroma 运行数据库 |
| `tasks/gaia/memory/` | `cleanup_staging/files/2026-08-21/tasks/gaia/memory/` | 运行时记忆目录 |
| `tasks/gaia/search/agent_search_output/` | `cleanup_staging/files/2026-08-21/tasks/gaia/search/agent_search_output/` | 可再生成的搜索状态；恢复旧搜索前需放回 |
| `tasks/gaia/search/output_memory.jsonl` | `cleanup_staging/files/2026-08-21/tasks/gaia/search/output_memory.jsonl` | 模块演化输出 |
| `tasks/gaia/search/output_planning.jsonl` | `cleanup_staging/files/2026-08-21/tasks/gaia/search/output_planning.jsonl` | 模块演化输出 |
| `tasks/gaia/search/output_reasoning.jsonl` | `cleanup_staging/files/2026-08-21/tasks/gaia/search/output_reasoning.jsonl` | 模块演化输出 |
| `tasks/gaia/search/output_tooluse.jsonl` | `cleanup_staging/files/2026-08-21/tasks/gaia/search/output_tooluse.jsonl` | 模块演化输出 |
| `tasks/gaia/arxiv_search.html` | `cleanup_staging/files/2026-08-21/tasks/gaia/arxiv_search.html` | 临时网页抓取结果 |
| `tasks/gaia/search/hep_lat_jan2020.html` | `cleanup_staging/files/2026-08-21/tasks/gaia/search/hep_lat_jan2020.html` | 临时网页抓取结果 |
| `tasks/gaia/search/standards_1959.txt` | `cleanup_staging/files/2026-08-21/tasks/gaia/search/standards_1959.txt` | 临时工具输出 |
| `gaia_zip_cache/` | `cleanup_staging/files/2026-08-21/gaia_zip_cache/` | 解压产生的重复附件缓存 |

下列六个文件是未被代码读取的分级 metadata 副本；核心运行只读取各 split 的 `metadata.parquet`：

| 原始位置 | 待清理位置 |
| --- | --- |
| `tasks/gaia/data/gaia/test/metadata.level1.parquet` | `cleanup_staging/files/2026-08-21/tasks/gaia/data/gaia/test/metadata.level1.parquet` |
| `tasks/gaia/data/gaia/test/metadata.level2.parquet` | `cleanup_staging/files/2026-08-21/tasks/gaia/data/gaia/test/metadata.level2.parquet` |
| `tasks/gaia/data/gaia/test/metadata.level3.parquet` | `cleanup_staging/files/2026-08-21/tasks/gaia/data/gaia/test/metadata.level3.parquet` |
| `tasks/gaia/data/gaia/validation/metadata.level1.parquet` | `cleanup_staging/files/2026-08-21/tasks/gaia/data/gaia/validation/metadata.level1.parquet` |
| `tasks/gaia/data/gaia/validation/metadata.level2.parquet` | `cleanup_staging/files/2026-08-21/tasks/gaia/data/gaia/validation/metadata.level2.parquet` |
| `tasks/gaia/data/gaia/validation/metadata.level3.parquet` | `cleanup_staging/files/2026-08-21/tasks/gaia/data/gaia/validation/metadata.level3.parquet` |

## 全工程通用运行产物

| 原始位置 | 待清理位置 | 判定 |
| --- | --- | --- |
| `modules/__pycache__/` | `cleanup_staging/files/2026-08-21/modules/__pycache__/` | Python 字节码缓存 |
| `tasks/m3tooleval/tasks/__pycache__/` | `cleanup_staging/files/2026-08-21/tasks/m3tooleval/tasks/__pycache__/` | 已被 Git 跟踪的字节码缓存 |
| `tasks/m3tooleval/tasks/impl/__pycache__/` | `cleanup_staging/files/2026-08-21/tasks/m3tooleval/tasks/impl/__pycache__/` | 已被 Git 跟踪的字节码缓存 |
| `tasks/m3tooleval/tasks/impl/web_browsing/__pycache__/` | `cleanup_staging/files/2026-08-21/tasks/m3tooleval/tasks/impl/web_browsing/__pycache__/` | 已被 Git 跟踪的字节码缓存 |
| `tasks/sciworld/data/baseline_results/.DS_Store` | `cleanup_staging/files/2026-08-21/tasks/sciworld/data/baseline_results/.DS_Store` | macOS 元数据 |
| `tasks/sciworld/agentboard/wandb/` | `cleanup_staging/files/2026-08-21/tasks/sciworld/agentboard/wandb/` | 1,541 个 W&B 本地运行文件，约 293 MB；源码会按需重新生成 |
| `tasks/sciworld/agentboard/新建 文本文档.txt` | `cleanup_staging/files/2026-08-21/tasks/sciworld/agentboard/新建 文本文档.txt` | README 已覆盖的临时命令备忘 |

## 保留项说明

- `tasks/gaia/data/gaia/` 的 `metadata.parquet` 与附件是三条测试命令的硬依赖，因此没有作为垃圾迁移。
- `tasks/gaia/.env` 是本机三条命令读取的私密运行配置，保留在原位置且继续被 Git 忽略；可公开复制的模板为 `.env.example`。
- 原 `tasks/gaia/search/` 的源码和四个模块候选 JSON 是完整 AgentSquare 模块搜索能力，现已统一迁至 `search/gaia/`；`tasks/gaia/gaia_question_classification.json` 继续作为搜索输入保留。
- `tasks/gaia/run_test_combos.sh` 是模块组合对比脚本，保留。
- `tasks/gaia/gaia_question_classification.md` 是搜索分类的人类可审计说明，保留。

## 恢复方式

恢复单个项目时，将对应待清理路径移回表中的原始位置即可。例如：

```bash
mv cleanup_staging/files/2026-08-21/tasks/gaia/results tasks/gaia/results
```

恢复前应确认目标位置不存在，避免覆盖后来生成的新文件。
