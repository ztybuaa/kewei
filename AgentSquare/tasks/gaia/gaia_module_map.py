"""GAIA Module Map for AgentSquare framework.

Maps module names to their implementations.
"""
import importlib
import sys

from gaia_reasoning_modules import (
    ReasoningIO,
    ReasoningCOT,
    ReasoningCOTSC,
    ReasoningTOT,
    ReasoningReAct,
    ReasoningSelfRefine,
    ReasoningDILU,
)
from gaia_planning_modules import (
    PlanningIO,
    PlanningDEPS,
    PlanningGAIA,
)
from gaia_tooluse_modules import (
    TooluseIO,
    TooluseFormer,
    TooluseAnyTool,
)
from gaia_memory_modules import (
    MemoryDILU,
    MemoryVoyager,
    MemoryTP,
    MemoryGenerative,
    MemorySession,
)


def get_test_module(module_type: str):
    """
    Dynamically load test module for a given type.
    Used for testing newly generated modules during evolution.
    """
    module_name = f"gaia_{module_type}_modules"
    class_name = f"{module_type.capitalize()}Test"

    try:
        # Reload module to get latest code
        if module_name in sys.modules:
            module = importlib.reload(sys.modules[module_name])
        else:
            module = importlib.import_module(module_name)

        if hasattr(module, class_name):
            return getattr(module, class_name)
    except Exception as e:
        print(f"[Warning] Failed to load test module {class_name}: {e}")

    return None


def ModuleMap(
    planning: str = "none",
    reasoning: str = "react",
    tooluse: str = "none",
    memory: str = "none",
):
    """Map module names to their implementations.

    Args:
        planning: Planning module name
        reasoning: Reasoning module name
        tooluse: Tool use module name
        memory: Memory module name

    Returns:
        Tuple of (planning_module, reasoning_module, tooluse_module, memory_module)
    """
    planning_map = {
        "none": None,
        "io": PlanningIO,
        "deps": PlanningDEPS,
        "gaia": PlanningGAIA,  # GAIA 专用，有工具推荐和任务分析
    }

    reasoning_map = {
        "io": ReasoningIO,
        "cot": ReasoningCOT,
        "cotsc": ReasoningCOTSC,
        "tot": ReasoningTOT,
        "react": ReasoningReAct,
        "selfrefine": ReasoningSelfRefine,
        "dilu": ReasoningDILU,
    }

    tooluse_map = {
        "none": None,
        "io": TooluseIO,
        "former": TooluseFormer,      # 投票选择
        "anytool": TooluseAnyTool,    # 分类选择
    }

    memory_map = {
        "none": None,
        "dilu": MemoryDILU,
        "voyage": MemoryVoyager,
        "voyager": MemoryVoyager,
        "tp": MemoryTP,
        "generative": MemoryGenerative,
        "session": MemorySession,  # 只在当前运行内有效，下次运行清空
    }

    # Get module keys
    planning_key = (planning or "none").lower()
    reasoning_key = (reasoning or "react").lower()
    tooluse_key = (tooluse or "none").lower()
    memory_key = (memory or "none").lower()

    if planning_key == "test":
        test_cls = get_test_module("planning")
        if test_cls is None:
            raise RuntimeError("PlanningTest was requested but could not be loaded")
        planning_map["test"] = test_cls

    if reasoning_key == "test":
        test_cls = get_test_module("reasoning")
        if test_cls is None:
            raise RuntimeError("ReasoningTest was requested but could not be loaded")
        reasoning_map["test"] = test_cls

    if tooluse_key == "test":
        test_cls = get_test_module("tooluse")
        if test_cls is None:
            raise RuntimeError("TooluseTest was requested but could not be loaded")
        tooluse_map["test"] = test_cls

    if memory_key == "test":
        test_cls = get_test_module("memory")
        if test_cls is None:
            raise RuntimeError("MemoryTest was requested but could not be loaded")
        memory_map["test"] = test_cls

    if planning_key not in planning_map:
        raise ValueError(f"Unknown planning module '{planning}'. Choose from: {', '.join(planning_map)}")
    if reasoning_key not in reasoning_map:
        raise ValueError(f"Unknown reasoning module '{reasoning}'. Choose from: {', '.join(reasoning_map)}")
    if tooluse_key not in tooluse_map:
        raise ValueError(f"Unknown tooluse module '{tooluse}'. Choose from: {', '.join(tooluse_map)}")
    if memory_key not in memory_map:
        raise ValueError(f"Unknown memory module '{memory}'. Choose from: {', '.join(memory_map)}")

    return (
        planning_map[planning_key],
        reasoning_map[reasoning_key],
        tooluse_map[tooluse_key],
        memory_map[memory_key],
    )
