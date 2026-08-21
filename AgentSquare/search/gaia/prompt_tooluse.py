"""
GAIA Tool Use Module Evolution Prompts
"""
import json

Tooluse_example = {
    "thought": "**Insights:**\nYour insights on tooluse module.\n**Overall Idea:**\nYour tooluse module description.\n**Implementation:**\nDescribe the implementation.",
    "module type": "tooluse",
    "name": "Name of your proposed tooluse module",
    "code": """
class TooluseNEW(TooluseBase):
    def __call__(self, task_type: str, tool_instruction: str, feedback_previous_tools: str) -> str:
        # Your tool selection logic
        prompt = f'Select best tool for: {tool_instruction}\\nAvailable: web_search, python, fetch_url, wikipedia_api, calculator'
        return llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
"""
}

tooluse_IO = {
    "thought": "Input task and directly suggest tool",
    "name": "IO",
    "module type": "tooluse",
    "code": """
class TooluseIO(TooluseBase):
    def __call__(self, task_type: str, tool_instruction: str, feedback_previous_tools: str) -> str:
        prompt = f'Given this task, suggest the best tool.\\nTask: {tool_instruction}\\nAvailable: web_search, python, fetch_url, wikipedia_api, calculator\\nTool:'
        return llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
""",
    "performance": 0.45
}

tooluse_Selection = {
    "thought": "LLM-based tool selection with task analysis",
    "name": "Selection",
    "module type": "tooluse",
    "code": """
class TooluseSelection(TooluseBase):
    def __call__(self, task_type: str, tool_instruction: str, feedback_previous_tools: str) -> str:
        prompt = f'''Select the best tool for this task.

Task: {tool_instruction}
Previous results: {feedback_previous_tools[:500] if feedback_previous_tools else 'None'}

Available tools:
- web_search: Search the web for information
- python: Run Python code for calculations
- fetch_url: Get webpage content directly
- wikipedia_api: Get Wikipedia article
- calculator: Simple math calculation

Best tool:'''
        return llm_response(prompt=prompt, model=self.llm_type, temperature=0.1)
""",
    "performance": 0.48
}

tooluse_GAIA = {
    "thought": "GAIA-specific tool hints based on task keywords",
    "name": "GAIA",
    "module type": "tooluse",
    "code": """
class TooluseGAIA(TooluseBase):
    def __call__(self, task_type: str, tool_instruction: str, feedback_previous_tools: str) -> str:
        inst = tool_instruction.lower()
        if any(w in inst for w in ['calculate', 'compute', 'sum', 'average', 'total']):
            return 'Hint: Use python or calculator for computation'
        if any(w in inst for w in ['search', 'find', 'look up', 'what is']):
            return 'Hint: Use web_search for information retrieval'
        if 'wikipedia' in inst:
            return 'Hint: Use wikipedia_api'
        if any(w in inst for w in ['url', 'website', 'page']):
            return 'Hint: Use fetch_url'
        return None
""",
    "performance": 0.5
}

system_prompt = """You are a helpful assistant. Make sure to return in a WELL-FORMED JSON object."""

base = """# Overview
You are designing tool use modules for LLM agents on GAIA benchmark.

# Available Tools for GAIA:
- web_search: Search the web (Serper API)
- python: Execute Python code
- fetch_url: Fetch webpage content
- wikipedia_api: Get Wikipedia articles
- calculator: Math calculations
- pdf_text: Extract text from PDF
- read_file: Read local files

# Tooluse Module Template:
```python
class TooluseBase:
    def __init__(self, llms_type):
        self.llm_type = llms_type[0] if isinstance(llms_type, list) else llms_type

    def __call__(self, task_type: str, tool_instruction: str, feedback_previous_tools: str) -> str:
        # Return tool suggestion or hint
        pass
```

# Discovered archive:
[ARCHIVE]

# Output format:
[Tooluse_example]

Design a new tooluse module to improve tool selection for GAIA tasks.
"""

def get_prompt_tooluse(current_archive, last_feedback=None):
    archive_str = ",\n".join([json.dumps(sol) for sol in current_archive])
    archive_str = f"[{archive_str}]"
    prompt = base.replace("[ARCHIVE]", archive_str)
    prompt = prompt.replace("[Tooluse_example]", json.dumps(Tooluse_example))
    if last_feedback:
        prompt += f"\n\nFeedback: {last_feedback}"
    return system_prompt, prompt

def get_init_archive_tooluse():
    return [tooluse_IO, tooluse_Selection, tooluse_GAIA]
