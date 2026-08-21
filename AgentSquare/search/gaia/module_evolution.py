"""
GAIA Module Evolution
Generates new module variants through LLM-based code generation.
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

if __package__:
    from .utils import llm_json_response, append_jsonl
    from .prompt_planning import get_prompt_planning, get_init_archive_planning
    from .prompt_reasoning import get_prompt_reasoning, get_init_archive_reasoning
    from .prompt_memory import get_prompt_memory, get_init_archive_memory
    from .prompt_tooluse import get_prompt_tooluse, get_init_archive_tooluse
else:
    from utils import llm_json_response, append_jsonl
    from prompt_planning import get_prompt_planning, get_init_archive_planning
    from prompt_reasoning import get_prompt_reasoning, get_init_archive_reasoning
    from prompt_memory import get_prompt_memory, get_init_archive_memory
    from prompt_tooluse import get_prompt_tooluse, get_init_archive_tooluse


SEARCH_DIR = Path(__file__).resolve().parent


def evolution(
    current_agent: Dict[str, str],
    planning_archive: List[Dict],
    reasoning_archive: List[Dict],
    tooluse_archive: List[Dict],
    memory_archive: List[Dict]
) -> Tuple[List[Dict[str, str]], Dict, Dict, Dict, Dict]:
    """
    Generate new agent variants through module evolution.

    Args:
        current_agent: Current agent configuration
        planning_archive: Archive of planning modules
        reasoning_archive: Archive of reasoning modules
        tooluse_archive: Archive of tooluse modules
        memory_archive: Archive of memory modules

    Returns:
        Tuple of:
        - evolution_agents: List of new agent configurations
        - next_planning: New planning module
        - next_reasoning: New reasoning module
        - next_memory: New memory module
        - next_tooluse: New tooluse module
    """
    evolution_agents = []

    # Filter out 'None' modules and extract feedback
    def filter_archive(archive):
        modules = []
        last_feedback = None
        for item in archive:
            if item.get('name', '').lower() != 'none':
                item_copy = {k: v for k, v in item.items() if k != 'feedback'}
                modules.append(item_copy)
                if 'feedback' in item and item['feedback']:
                    last_feedback = item['feedback']
        return modules, last_feedback

    planning_modules, planning_feedback = filter_archive(planning_archive)
    reasoning_modules, reasoning_feedback = filter_archive(reasoning_archive)
    memory_modules, memory_feedback = filter_archive(memory_archive)
    tooluse_modules, tooluse_feedback = filter_archive(tooluse_archive)

    # Get evolution prompts
    sys_planning, prompt_planning = get_prompt_planning(planning_modules, planning_feedback)
    sys_reasoning, prompt_reasoning = get_prompt_reasoning(reasoning_modules, reasoning_feedback)
    sys_memory, prompt_memory = get_prompt_memory(memory_modules, memory_feedback)
    sys_tooluse, prompt_tooluse = get_prompt_tooluse(tooluse_modules, tooluse_feedback)

    required_keys = ["name", "thought", "module type", "code"]

    def ensure_keys(response: Dict) -> bool:
        return all(key in response for key in required_keys)

    try:
        # Generate new modules
        msg_planning = [{"role": "system", "content": sys_planning}, {"role": "user", "content": prompt_planning}]
        msg_reasoning = [{"role": "system", "content": sys_reasoning}, {"role": "user", "content": prompt_reasoning}]
        msg_memory = [{"role": "system", "content": sys_memory}, {"role": "user", "content": prompt_memory}]
        msg_tooluse = [{"role": "system", "content": sys_tooluse}, {"role": "user", "content": prompt_tooluse}]

        # Get responses with retry for missing keys
        print("  Generating planning module...", flush=True)
        next_planning = llm_json_response(msg_planning)
        retry_count = 0
        while not ensure_keys(next_planning) and retry_count < 3:
            next_planning = llm_json_response(msg_planning)
            retry_count += 1

        print("  Generating reasoning module...", flush=True)
        next_reasoning = llm_json_response(msg_reasoning)
        retry_count = 0
        while not ensure_keys(next_reasoning) and retry_count < 3:
            next_reasoning = llm_json_response(msg_reasoning)
            retry_count += 1

        print("  Generating memory module...", flush=True)
        next_memory = llm_json_response(msg_memory)
        retry_count = 0
        while not ensure_keys(next_memory) and retry_count < 3:
            next_memory = llm_json_response(msg_memory)
            retry_count += 1

        print("  Generating tooluse module...", flush=True)
        next_tooluse = llm_json_response(msg_tooluse)
        retry_count = 0
        while not ensure_keys(next_tooluse) and retry_count < 3:
            next_tooluse = llm_json_response(msg_tooluse)
            retry_count += 1
        print("  Evolution complete.", flush=True)

        # Fix escape characters in code
        for module in [next_planning, next_reasoning, next_memory, next_tooluse]:
            if 'code' in module:
                module['code'] = module['code'].replace("'\n'", "'\\n'").replace(":\n'", ":\\n'")

        # Save generated modules
        append_jsonl(next_planning, SEARCH_DIR / 'output_planning.jsonl')
        append_jsonl(next_reasoning, SEARCH_DIR / 'output_reasoning.jsonl')
        append_jsonl(next_memory, SEARCH_DIR / 'output_memory.jsonl')
        append_jsonl(next_tooluse, SEARCH_DIR / 'output_tooluse.jsonl')

        # Create 4 new agents, each with one evolved module
        agent1 = {
            'planning': next_planning.get("name", "IO"),
            'reasoning': current_agent['reasoning'],
            'tooluse': current_agent['tooluse'],
            'memory': current_agent['memory']
        }
        agent2 = {
            'planning': current_agent['planning'],
            'reasoning': next_reasoning.get("name", "COT"),
            'tooluse': current_agent['tooluse'],
            'memory': current_agent['memory']
        }
        agent3 = {
            'planning': current_agent['planning'],
            'reasoning': current_agent['reasoning'],
            'tooluse': next_tooluse.get("name", "None"),
            'memory': current_agent['memory']
        }
        agent4 = {
            'planning': current_agent['planning'],
            'reasoning': current_agent['reasoning'],
            'tooluse': current_agent['tooluse'],
            'memory': next_memory.get("name", "DILU")
        }

        evolution_agents.extend([agent1, agent2, agent3, agent4])

    except Exception as e:
        print(f"Evolution error: {e}")
        # Return empty results on failure
        next_planning = {"name": "IO", "thought": "", "module type": "planning", "code": ""}
        next_reasoning = {"name": "COT", "thought": "", "module type": "reasoning", "code": ""}
        next_memory = {"name": "DILU", "thought": "", "module type": "memory", "code": ""}
        next_tooluse = {"name": "None", "thought": "", "module type": "tooluse", "code": ""}

    return evolution_agents, next_planning, next_reasoning, next_memory, next_tooluse


if __name__ == "__main__":
    # Test evolution
    current = {'planning': 'None', 'reasoning': 'IO', 'tooluse': 'None', 'memory': 'None'}

    planning_archive = get_init_archive_planning()
    reasoning_archive = get_init_archive_reasoning()
    tooluse_archive = get_init_archive_tooluse()
    memory_archive = get_init_archive_memory()

    agents, p, r, m, t = evolution(
        current,
        planning_archive,
        reasoning_archive,
        tooluse_archive,
        memory_archive
    )

    print("Generated agents:")
    for a in agents:
        print(a)

    print("\nNew planning module:", p.get('name'))
    print("New reasoning module:", r.get('name'))
    print("New memory module:", m.get('name'))
    print("New tooluse module:", t.get('name'))
