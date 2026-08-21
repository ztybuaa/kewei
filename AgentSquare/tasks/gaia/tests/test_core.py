from __future__ import annotations

import sys
import unittest
from pathlib import Path


GAIA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = GAIA_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(GAIA_DIR))

from gaia_env import GAIAEnv
from gaia_module_map import ModuleMap
from gaia_run_agentsquare import is_correct, normalize_cli_args, parse_indices
from workflow import workflow_with_answer
from search.gaia.agent_search import (
    GAIA_TASK_DIR,
    SEARCH_DIR,
    load_question_classification,
)


class _ToolUse:
    def __init__(self, recommendation: str):
        self.recommendation = recommendation
        self.context = ""

    def set_task_context(self, task_description: str) -> None:
        self.context = task_description

    def __call__(self, **_kwargs):
        return self.recommendation


class _Reasoning:
    def __init__(self, answer: str):
        self.answer = answer
        self.last_prompt = ""

    def __call__(self, task_description: str, feedback: str = "") -> str:
        self.last_prompt = task_description
        return f"FINAL ANSWER: {self.answer}"


class _Memory:
    def __init__(self):
        self.items = []

    def store(self, item: str) -> None:
        self.items.append(item)


class _Solver:
    planning = None

    def __init__(self, reasoning, tooluse=None, memory=None):
        self.reasoning = reasoning
        self.tooluse = tooluse
        self.memory = memory


class CoreTests(unittest.TestCase):
    def test_report_metric_is_normalized_exact_match(self):
        self.assertTrue(is_correct("  Beijing  ", "beijing"))
        self.assertFalse(is_correct("17", "17000"))
        self.assertFalse(is_correct("42.0", "42"))
        self.assertFalse(is_correct("egalitarianism", "egalitarian"))

    def test_index_parser(self):
        self.assertEqual(parse_indices("0-2,2,5"), [0, 1, 2, 5])
        with self.assertRaises(ValueError):
            parse_indices("2-1")

    def test_report_single_line_cli_format_is_normalized(self):
        report_args = [
            " --model", "deepseek-chat",
            " --split", "validation",
            " --subset", "2023_level1",
            " --planning", "gaia",
            " --reasoning", "react",
            " --tooluse", "io",
            " --memory", "dilu",
            " --max_steps", "25",
            " --concurrency", "1",
        ]

        normalized = normalize_cli_args(report_args)

        self.assertEqual(normalized[::2], [
            "--model", "--split", "--subset", "--planning", "--reasoning",
            "--tooluse", "--memory", "--max_steps", "--concurrency",
        ])
        self.assertEqual(normalized[1::2], report_args[1::2])

    def test_module_map_rejects_unknown_configuration(self):
        with self.assertRaises(ValueError):
            ModuleMap(reasoning="not-a-module")

    def test_report_configurations_are_supported(self):
        level1 = ModuleMap(
            planning="gaia", reasoning="react", tooluse="io", memory="dilu"
        )
        level23 = ModuleMap(
            planning="gaia",
            reasoning="selfrefine",
            tooluse="former",
            memory="voyager",
        )

        self.assertEqual([module.__name__ for module in level1], [
            "PlanningGAIA", "ReasoningReAct", "TooluseIO", "MemoryDILU"
        ])
        self.assertEqual([module.__name__ for module in level23], [
            "PlanningGAIA", "ReasoningSelfRefine", "TooluseFormer", "MemoryVoyager"
        ])

    def test_tooluse_recommendation_reaches_reasoning(self):
        reasoning = _Reasoning("42")
        tooluse = _ToolUse('TOOL: calculator\nINPUT: "6 * 7"')
        solver = _Solver(reasoning=reasoning, tooluse=tooluse)
        env = GAIAEnv(question="What is 6 * 7?", ground_truth="42", max_steps=1)

        reward, answer = workflow_with_answer(solver, env)

        self.assertEqual((reward, answer), (1.0, "42"))
        self.assertIn("[TOOLUSE MODULE RECOMMENDATION]", reasoning.last_prompt)
        self.assertIn("calculator", reasoning.last_prompt)

    def test_successful_experience_is_stored(self):
        memory = _Memory()
        solver = _Solver(reasoning=_Reasoning("42"), memory=memory)
        env = GAIAEnv(question="What is 6 * 7?", ground_truth="42", max_steps=1)

        workflow_with_answer(solver, env)

        self.assertEqual(len(memory.items), 1)
        self.assertIn("Answer: 42", memory.items[0])

    def test_gaia_search_uses_repository_layout(self):
        self.assertEqual(GAIA_TASK_DIR, GAIA_DIR)
        self.assertEqual(SEARCH_DIR, REPO_ROOT / "search" / "gaia")
        self.assertTrue((SEARCH_DIR / "agent_search.py").is_file())
        self.assertFalse((GAIA_DIR / "search").exists())
        self.assertEqual(
            sorted(load_question_classification()),
            ["Level1", "Level2", "Level3", "all_types", "summary"],
        )


if __name__ == "__main__":
    unittest.main()
