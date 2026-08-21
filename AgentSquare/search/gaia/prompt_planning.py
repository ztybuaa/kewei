"""
GAIA Planning Module Evolution Prompts
"""
import json

# GAIA task examples for planning
GAIA_PLANNING_EXAMPLES = {
    "factual": '''Question: What is the atomic number of the element that was first isolated by Humphry Davy in 1808 using electrolysis?
sub-task 1: {"reasoning instruction": "Search for elements isolated by Humphry Davy in 1808", "tool instruction": "Use web_search"}
sub-task 2: {"reasoning instruction": "Find the atomic number of the identified element", "tool instruction": "Use web_search or wikipedia_api"}
sub-task 3: {"reasoning instruction": "Verify and provide final answer", "tool instruction": "None"}''',

    "calculation": '''Question: If a train travels at 60 mph for 2.5 hours, then at 80 mph for 1.75 hours, what is the total distance in kilometers?
sub-task 1: {"reasoning instruction": "Calculate distance for first segment (60 mph × 2.5 hours)", "tool instruction": "Use calculator or python"}
sub-task 2: {"reasoning instruction": "Calculate distance for second segment (80 mph × 1.75 hours)", "tool instruction": "Use calculator or python"}
sub-task 3: {"reasoning instruction": "Convert total miles to kilometers and provide answer", "tool instruction": "Use calculator or python"}''',

    "multi_hop": '''Question: Which word from a 2022 AI regulation paper is also used to describe a society type in a 2016 Physics paper?
sub-task 1: {"reasoning instruction": "Find the 2022 AI regulation paper and identify key terms", "tool instruction": "Use web_search"}
sub-task 2: {"reasoning instruction": "Search for the 2016 Physics and Society paper", "tool instruction": "Use web_search"}
sub-task 3: {"reasoning instruction": "Cross-reference terms to find the common word", "tool instruction": "Use python for comparison"}
sub-task 4: {"reasoning instruction": "Verify the word describes a society type", "tool instruction": "Use web_search"}'''
}

Planning_example = {
    "thought": "**Insights:**\nYour insights on what should be the next interesting planning module for GAIA.\n**Overall Idea:**\nYour planning module description.\n**Implementation:**\nDescribe the implementation.",
    "module type": "planning",
    "name": "Name of your proposed planning module",
    "code": """
class PlanningNEW(PlanningBase):
    def __call__(self, task_type: str, task_description: str, feedback: str = '') -> List[Dict]:
        few_shot = GAIA_PLANNING_EXAMPLES.get(task_type, GAIA_PLANNING_EXAMPLES['factual'])

        if feedback == '':
            prompt = f'''You are a planner for GAIA benchmark tasks.
[Your planning prompt here]
Examples:
{few_shot}

Question: {task_description}
'''
        else:
            prompt = f'''You are a planner for GAIA benchmark tasks.
[Your planning prompt here]
Examples:
{few_shot}

Feedback: {feedback}
Question: {task_description}
'''
        response = llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
        return self._parse_plan(response)
"""
}

planning_IO = {
    "thought": "Input the task description to a LLM and directly output the sub-tasks",
    "name": "IO",
    "module type": "planning",
    "code": """
class PlanningIO(PlanningBase):
    def __call__(self, task_type: str, task_description: str, feedback: str = '') -> List[Dict]:
        few_shot = GAIA_PLANNING_EXAMPLES.get(task_type, GAIA_PLANNING_EXAMPLES['factual'])

        if feedback == '':
            prompt = f'''You are a planner who divides a GAIA question into several subtasks.
For each subtask, provide:
1. reasoning instruction: What to think about or find
2. tool instruction: Which tool to use (web_search, python, fetch_url, wikipedia_api, calculator)

Examples:
{few_shot}

Question: {task_description}
'''
        else:
            prompt = f'''You are a planner who divides a GAIA question into several subtasks.
Previous feedback: {feedback}

Examples:
{few_shot}

Question: {task_description}
'''
        response = llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
        return self._parse_plan(response)
""",
    "performance": 0.5
}

planning_DEPS = {
    "thought": "Generate sub-goals for multi-step GAIA reasoning tasks",
    "name": "DEPS",
    "module type": "planning",
    "code": """
class PlanningDEPS(PlanningBase):
    def __call__(self, task_type: str, task_description: str, feedback: str = '') -> List[Dict]:
        few_shot = GAIA_PLANNING_EXAMPLES.get(task_type, GAIA_PLANNING_EXAMPLES['multi_hop'])

        prompt = f'''You are an expert planner. Generate sequences of sub-goals for this GAIA question.
Think about what information needs to be gathered and in what order.

Examples:
{few_shot}

Question: {task_description}
'''
        if feedback:
            prompt += f'\\nFeedback: {feedback}'

        response = llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
        return self._parse_plan(response)
""",
    "performance": 0.45
}

planning_GAIA = {
    "thought": "GAIA-specific planning that analyzes question type and recommends search strategy",
    "name": "GAIA",
    "module type": "planning",
    "code": """
class PlanningGAIA(PlanningBase):
    def __call__(self, task_type: str, task_description: str, feedback: str = '') -> List[Dict]:
        # First classify the question type
        classify_prompt = f'''Classify this GAIA question:
Question: {task_description}

Types:
- factual: Simple fact lookup
- calculation: Math/computation needed
- multi_hop: Multiple searches required

Type:'''
        q_type = llm_response(prompt=classify_prompt, model=self.llm_type, temperature=0.1).strip().lower()

        few_shot = GAIA_PLANNING_EXAMPLES.get(q_type, GAIA_PLANNING_EXAMPLES['multi_hop'])

        prompt = f'''Analyze this GAIA question and create a plan.

Question type: {q_type}
Question: {task_description}

Create 2-4 sub-tasks. For each:
1. reasoning instruction: What to find/compute
2. tool instruction: Tool to use (web_search, python, fetch_url, wikipedia_api, calculator)

Examples:
{few_shot}
'''
        response = llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
        return self._parse_plan(response)
""",
    "performance": 0.55
}

system_prompt = """You are a helpful assistant. Make sure to return in a WELL-FORMED JSON object."""

base = """# Overview
You are an expert machine learning researcher testing various LLM agents. Your objective is to design planning modules to solve complex tasks. The agents have four modules: planning (decomposing tasks), reasoning (addressing sub-tasks), tool use (selecting tools), and memory (storing experiences).

Your aim is to design an agent with optimal planning module for GAIA benchmark (General AI Assistant benchmark for question answering with tools).

# Task Overview:
GAIA is a benchmark for evaluating AI assistants on real-world questions requiring:
- Web search and information retrieval
- Multi-step reasoning
- Mathematical calculations
- File processing (PDF, images, audio)
- Cross-referencing multiple sources

# A task planning trajectory from GAIA:
Question: What is the atomic number of the element discovered by Marie Curie that is named after her native country?
Planning module output:
sub-task 1: {"reasoning instruction": "Search for elements discovered by Marie Curie", "tool instruction": "Use web_search"}
sub-task 2: {"reasoning instruction": "Identify which element is named after her native country (Poland)", "tool instruction": "Use wikipedia_api"}
sub-task 3: {"reasoning instruction": "Find the atomic number of Polonium", "tool instruction": "Use web_search"}

# Planning Module Template:
```python
from typing import List, Dict
if __package__:
    from .utils import llm_response
else:
    from utils import llm_response

class PlanningBase:
    def __init__(self, llms_type):
        self.plan = []
        self.llm_type = llms_type[0] if isinstance(llms_type, list) else llms_type

    def _parse_plan(self, response: str) -> List[Dict]:
        # Parse sub-tasks from response
        import re, ast
        dict_strings = re.findall(r"\\{[^{}]*\\}", response)
        dicts = []
        for ds in dict_strings[:4]:  # Limit to 4 sub-tasks
            try:
                dicts.append(ast.literal_eval(ds))
            except:
                pass
        return dicts if dicts else [{"reasoning instruction": "Answer the question", "tool instruction": "web_search"}]
```

# Discovered architecture archive
Here is the archive of the discovered planning module architectures:

[ARCHIVE]

The performance represents the accuracy on GAIA benchmark.

# Output Instruction and Example:
The first key should be ("thought"), capturing your thought process.
The second key ("name") is your module name.
The third key ("module type") should be "planning".
The last key ("code") is the Python code.

Here is an example:

[Planning_example]

# Your task
Design a new planning module to maximize GAIA benchmark performance.
Observe discovered modules and think about improvements.
THINK OUTSIDE THE BOX.
"""

def get_prompt_planning(current_archive, last_feedback=None):
    """Get evolution prompt for planning module."""
    archive_str = ",\n".join([json.dumps(sol) for sol in current_archive])
    archive_str = f"[{archive_str}]"
    prompt = base.replace("[ARCHIVE]", archive_str)
    prompt = prompt.replace("[Planning_example]", json.dumps(Planning_example))

    if last_feedback:
        prompt += f"\n\n# Feedback from last iteration:\n{last_feedback}"

    return system_prompt, prompt

def get_init_archive_planning():
    """Get initial planning module archive."""
    return [planning_IO, planning_DEPS, planning_GAIA]
