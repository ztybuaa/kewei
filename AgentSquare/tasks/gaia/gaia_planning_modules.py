"""GAIA Planning Modules for AgentSquare framework.

These modules decompose GAIA tasks into sub-tasks.
"""

import re
import ast
from typing import Dict, List

try:
    from .gaia_utils import llm_response
except ImportError:
    from gaia_utils import llm_response


class PlanningBase:
    """Base class for GAIA planning modules."""

    def __init__(self, llms_type: List[str]):
        self.plan: List[Dict] = []
        self.llm_type = llms_type[0] if llms_type else "deepseek-chat"

    def __call__(
        self,
        task_type: str,
        task_description: str,
        feedback: str = "",
    ) -> List[Dict]:
        """Generate a plan (list of sub-tasks)."""
        raise NotImplementedError("Subclasses must implement __call__")

    def _parse_plan(self, response: str) -> List[Dict]:
        """Parse plan from LLM response."""
        # Try to extract JSON-like dicts
        dict_strings = re.findall(r"\{[^{}]*\}", response)
        dicts = []
        for ds in dict_strings:
            try:
                d = ast.literal_eval(ds)
                if isinstance(d, dict):
                    dicts.append(d)
            except:
                continue

        if dicts:
            return dicts

        # Fallback: parse numbered list
        lines = response.strip().split("\n")
        plan = []
        for line in lines:
            line = line.strip()
            if re.match(r"^\d+[\.\)]\s*", line):
                content = re.sub(r"^\d+[\.\)]\s*", "", line)
                plan.append({"reasoning instruction": content})

        return plan if plan else [{"reasoning instruction": task_description}]


class PlanningIO(PlanningBase):
    """Simple input-output planning."""

    def __call__(
        self,
        task_type: str,
        task_description: str,
        feedback: str = "",
    ) -> List[Dict]:
        prompt = f"""You are a planner who divides a task into several sub-tasks.
For each sub-task, provide a reasoning instruction.

Task: {task_description}

Output format (list of dicts):
{{"reasoning instruction": "step 1 description"}}
{{"reasoning instruction": "step 2 description"}}
...

Your plan:"""

        response = llm_response(
            prompt=prompt,
            model=self.llm_type,
            temperature=0.0,
            max_tokens=500,
        )

        self.plan = self._parse_plan(response or "")
        return self.plan


class PlanningDEPS(PlanningBase):
    """DEPS-style planning with sub-goals."""

    def __call__(
        self,
        task_type: str,
        task_description: str,
        feedback: str = "",
    ) -> List[Dict]:
        prompt = f"""You are a helper AI agent. Generate a sequence of sub-goals for solving this GAIA benchmark task.

Task: {task_description}

For each sub-goal, specify:
1. What information needs to be gathered
2. Which tool might be helpful
3. What the expected output should be

Output format:
{{"reasoning instruction": "Search for X using web_search", "tool hint": "web_search"}}
{{"reasoning instruction": "Extract data from Y", "tool hint": "read_file"}}
{{"reasoning instruction": "Calculate Z", "tool hint": "calculator"}}

Your sub-goals:"""

        response = llm_response(
            prompt=prompt,
            model=self.llm_type,
            temperature=0.0,
            max_tokens=600,
        )

        self.plan = self._parse_plan(response or "")
        return self.plan


class PlanningGAIA(PlanningBase):
    """GAIA-specific planning with task analysis."""

    def __call__(
        self,
        task_type: str,
        task_description: str,
        feedback: str = "",
    ) -> List[Dict]:
        # Check for attached files
        has_attachment = "attached" in task_description.lower() or "file" in task_description.lower()

        prompt = f"""Analyze this GAIA benchmark question and create a focused execution plan.

Question: {task_description}

TASK ANALYSIS:
1. Identify the EXACT information needed for the answer
2. Identify key entities (names, dates, organizations, documents)
3. Note if files are attached that need processing
4. Determine if calculation is required

PLANNING GUIDELINES:
- Keep plan SHORT (2-4 steps max)
- Each step should have ONE clear goal
- Prefer specific searches over broad ones
- If a file is attached, first step should read it
- Final step should be verification/answer extraction

TOOL RECOMMENDATIONS:
- Wikipedia facts → wikipedia_api
- Current/recent info → web_search
- PDF/file content → read_file or pdf_text
- JSON/data files → python (with json.load)
- Calculations → python or calculator
- Academic papers → semantic_scholar
- Chemical data → pubchem_search

Output your plan (2-4 steps):
{{"reasoning instruction": "Step description", "primary_tool": "tool_name"}}

Your plan:"""

        response = llm_response(
            prompt=prompt,
            model=self.llm_type,
            temperature=0.0,
            max_tokens=600,
        )

        self.plan = self._parse_plan(response or "")

        # Ensure plan is not too long (max 4 steps)
        if len(self.plan) > 4:
            self.plan = self.plan[:4]

        return self.plan

























