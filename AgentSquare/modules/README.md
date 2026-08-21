# AgentSquare 模块接口

AgentSquare 将智能体拆为 Planning、Reasoning、ToolUse、Memory 四类可替换模块。新增实现应遵守这里的输入输出接口，以便任务环境和模块搜索可以组合调用。

## Reasoning 接口

Reasoning 模块按顺序处理子任务。它接收当前任务描述和可选反馈，返回当前步骤的推理或行动结果。

主要类：

1. `ReasoningBase`：处理角色提示、任务上下文和记忆。
2. `ReasoningIO`、`ReasoningCOT`、`ReasoningTOT` 等：继承基类的具体推理策略。

```python
class ReasoningBase:
    def __init__(self, profile_type_prompt: str, llms_type: list[str]):
        # profile_type_prompt：大语言模型的角色提示
        # llms_type：模型类型列表，默认使用第一个模型

class ReasoningCOT(ReasoningBase):
    def __call__(self, task_description: str, feedback: str = ''):
        # task_description：当前待处理任务
        # feedback：用于修正推理的反馈
        return reasoning_result
        # reasoning_result：当前步骤的推理结果
```

## Memory 接口

Memory 模块存储并检索智能体过去的思考、动作和观测，使后续推理能够利用相关历史经验。

主要类：

1. `MemoryBase`：提供记忆管理的基础能力。
2. `MemoryDILU`、`MemoryGenerative` 等：实现记忆写入与检索策略。

```python
class MemoryDILU(MemoryBase):
    def __init__(self, llms_type: list[str]):
        # llms_type：模型类型列表，默认使用第一个模型

    def __call__(self, current_situation: str = ''):
        # current_situation：当前任务轨迹或待完成任务的状态
        return updated_memory_or_retrieved_memory
        # 返回更新后的记忆或与当前情境相关的检索结果
```

## Planning 接口

Planning 模块把高层复杂任务分解为可执行的子任务序列。每个子任务应包含推理说明和工具使用说明。

主要类：

1. `PlanningBase`：提供任务分解的基础能力。
2. `PlanningIO`、`PlanningDILU` 等：实现不同的提示构造与分解策略。

```python
class PlanningBase:
    def __init__(self, llms_type: list[str]):
        # llms_type：模型类型列表，默认使用第一个模型

    def __call__(self, task_type: str, task_description: str, feedback: str):
        # task_type：任务类型
        # task_description：任务的完整描述
        # feedback：用于修正规划的反馈
        return plan
        # plan：字典列表；每项包含子任务描述、推理说明和工具说明
```

## ToolUse 接口

ToolUse 模块根据任务和已有工具反馈，从预定义工具池中选择适合的工具，为 Reasoning 模块提供明确的工具建议。

主要类：

1. `ToolUseBase`：提供工具选择的基础能力。
2. `ToolUseIO`、`ToolUseToolBench` 等：实现具体的工具匹配策略。

```python
class ToolUseBase:
    def __init__(self, llms_type: list[str]):
        # llms_type：模型类型列表，默认使用第一个模型

class ToolUseIO(ToolUseBase):
    def __call__(
        self,
        task_description: str,
        tool_instruction: str,
        feedback_of_previous_tools: str,
    ):
        # task_description：当前任务描述
        # tool_instruction：规划模块给出的工具说明
        # feedback_of_previous_tools：先前工具调用的反馈
        return tooluse_result
        # tooluse_result：供推理模块使用的工具选择结果
```

具体任务可扩展参数，但不得静默改变这四类模块的核心语义。GAIA 的实际实现位于 `tasks/gaia/gaia_*_modules.py`，搜索候选描述位于 `search/gaia/*_modules.json`。
