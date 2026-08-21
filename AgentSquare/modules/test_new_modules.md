# 新模块测试流程

以在 ALFWorld 中新增 `ReasoningNew` 为例：

1. 按 [模块接口说明](README.md) 实现新模块，并保证类名和调用签名符合对应模块类型。
2. 将 `ReasoningNew` 注册到 `tasks/alfworld/module_map.py`，并把实现放入 `tasks/alfworld/reasoning_modules.py`。
3. 把 `tasks/alfworld/run.sh` 的 `--reasoning` 参数改为新模块名，然后执行 `sh run.sh`。
4. 检查任务能否加载该模块、输出是否符合环境协议，并与至少一个已有模块使用相同样本对比。

GAIA 使用独立路径：模块实现注册在 `tasks/gaia/gaia_module_map.py`，搜索候选库位于 `search/gaia/`，固定评测入口为 `tasks/gaia/gaia_run_agentsquare.py`。
