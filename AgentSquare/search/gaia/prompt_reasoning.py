"""
GAIA Reasoning Module Evolution Prompts
"""
import json

Reasoning_example = {
    "thought": "**Insights:**\nYour insights on reasoning module.\n**Overall Idea:**\nYour reasoning module description.\n**Implementation:**\nDescribe the implementation.",
    "module type": "reasoning",
    "name": "Name of your proposed reasoning module",
    "code": """
class ReasoningNEW(ReasoningBase):
    def __call__(self, task_description: str, feedback: str = '') -> str:
        prompt = self._build_gaia_prompt(task_description, strategy='cot')
        # Your custom reasoning logic here
        return llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
"""
}

reasoning_IO = {
    "thought": "Directly reason with problem as input and output the action",
    "name": "IO",
    "module type": "reasoning",
    "code": """
class ReasoningIO(ReasoningBase):
    def __call__(self, task_description: str, feedback: str = '') -> str:
        prompt = self._build_gaia_prompt(task_description, strategy='io')
        return llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
""",
    "performance": 0.4
}

reasoning_COT = {
    "thought": "Chain-of-thought: think step by step before deciding action",
    "name": "COT",
    "module type": "reasoning",
    "code": """
class ReasoningCOT(ReasoningBase):
    def __call__(self, task_description: str, feedback: str = '') -> str:
        prompt = self._build_gaia_prompt(task_description, strategy='cot')
        return llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
""",
    "performance": 0.5
}

reasoning_TOT = {
    "thought": "Tree-of-thought: explore multiple paths and vote for best",
    "name": "TOT",
    "module type": "reasoning",
    "code": """
class ReasoningTOT(ReasoningBase):
    def __call__(self, task_description: str, feedback: str = '') -> str:
        prompt = self._build_gaia_prompt(task_description, strategy='cot')
        candidates = llm_response(prompt=prompt, model=self.llm_type, temperature=0.7, n=3)
        return self._vote_best(task_description, candidates)

    def _vote_best(self, task, candidates):
        vote_prompt = f'Given these candidate actions for the task, vote for the best one:\\n'
        for i, c in enumerate(candidates):
            vote_prompt += f'{i+1}. {c}\\n'
        vote_prompt += 'Best action number:'
        result = llm_response(prompt=vote_prompt, model=self.llm_type, temperature=0.1)
        try:
            idx = int(re.search(r'\\d+', result).group()) - 1
            return candidates[idx] if 0 <= idx < len(candidates) else candidates[0]
        except:
            return candidates[0]
""",
    "performance": 0.52
}

reasoning_SelfRefine = {
    "thought": "Self-refine: generate action then verify format and improve",
    "name": "SelfRefine",
    "module type": "reasoning",
    "code": """
class ReasoningSelfRefine(ReasoningBase):
    def __call__(self, task_description: str, feedback: str = '') -> str:
        prompt = self._build_gaia_prompt(task_description, strategy='cot')
        result = llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
        return self.refine(result)

    def refine(self, result):
        if 'FINAL ANSWER' in result.upper():
            return result
        refine_prompt = f'''Check if this action follows correct format:
- TOOL: <name> followed by INPUT: <input>
- FINAL ANSWER: <answer>

Action: {result}

If correct, output "correct". If not, output the corrected version.'''
        feedback = llm_response(prompt=refine_prompt, model=self.llm_type, temperature=0.1)
        return result if 'correct' in feedback.lower() else feedback
""",
    "performance": 0.55
}

reasoning_ReAct = {
    "thought": "ReAct-style with explicit thought-action-observation loop",
    "name": "ReAct",
    "module type": "reasoning",
    "code": """
class ReasoningReAct(ReasoningBase):
    def __call__(self, task_description: str, feedback: str = '') -> str:
        prompt = self._build_gaia_prompt(task_description, strategy='react')
        return llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
""",
    "performance": 0.58
}

system_prompt = """You are a helpful assistant. Make sure to return in a WELL-FORMED JSON object."""

base = """# Overview
You are an expert designing reasoning modules for LLM agents on GAIA benchmark.

# Task Overview:
GAIA requires agents to:
- Use tools (web_search, python, fetch_url, etc.)
- Follow TOOL: <name> / INPUT: <input> format
- Give FINAL ANSWER: <answer> when done

# Reasoning Module Template:
```python
class ReasoningBase:
    def __init__(self, llms_type):
        self.llm_type = llms_type[0] if isinstance(llms_type, list) else llms_type
        self.memory_cache = ''

    def _build_gaia_prompt(self, task_description: str, strategy: str = 'io') -> str:
        base = '''You are an AI agent solving GAIA questions.
OUTPUT FORMAT:
- TOOL: <name> followed by INPUT: <input>
- FINAL ANSWER: <answer>

TOOLS: web_search, python, fetch_url, wikipedia_api, calculator
'''
        if strategy == 'cot':
            base += 'Think step by step.\\n'
        return base + task_description
```

# Discovered archive:
[ARCHIVE]

# Output format:
[Reasoning_example]

Design a new reasoning module to maximize GAIA performance.
"""

def get_prompt_reasoning(current_archive, last_feedback=None):
    archive_str = ",\n".join([json.dumps(sol) for sol in current_archive])
    archive_str = f"[{archive_str}]"
    prompt = base.replace("[ARCHIVE]", archive_str)
    prompt = prompt.replace("[Reasoning_example]", json.dumps(Reasoning_example))
    if last_feedback:
        prompt += f"\n\nFeedback: {last_feedback}"
    return system_prompt, prompt

def get_init_archive_reasoning():
    return [reasoning_IO, reasoning_COT, reasoning_TOT, reasoning_SelfRefine, reasoning_ReAct]
