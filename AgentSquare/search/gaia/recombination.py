"""
GAIA Module Recombination
Generates new agent configurations by combining different modules.
"""
from typing import Dict, List

if __package__:
    from .utils import llm_response
else:
    from utils import llm_response

# GAIA task description
GAIA_TASK_DESCRIPTION = '''GAIA (General AI Assistant) is a benchmark for evaluating AI assistants on real-world questions.
Tasks require:
- Web search and information retrieval
- Multi-step reasoning and planning
- Mathematical calculations
- File processing (PDF, images, audio)
- Cross-referencing multiple sources

The agent must use tools like web_search, python, fetch_url, wikipedia_api, and calculator to find answers.'''


def recombination(
    task_description: str,
    current_agent: Dict[str, str],
    planning_candidate: Dict[str, str],
    reasoning_candidate: Dict[str, str],
    tooluse_candidate: Dict[str, str],
    memory_candidate: Dict[str, str],
    tested_cases: List[Dict]
) -> List[Dict[str, str]]:
    """
    Generate new agent configurations through module recombination.

    Args:
        task_description: Description of the task
        current_agent: Current best agent configuration
        planning_candidate: Available planning modules
        reasoning_candidate: Available reasoning modules
        tooluse_candidate: Available tooluse modules
        memory_candidate: Available memory modules
        tested_cases: List of previously tested configurations with performance

    Returns:
        List of 4 new agent configurations
    """
    # Build prompt for LLM to suggest new combination
    prompt = f'''You are an AI agent expert. Design a LLM-based agent to solve:

{task_description}

The agent has four modules (can be None): planning, reasoning, tool use, memory.

Available modules:
- Planning: {planning_candidate}
- Reasoning: {reasoning_candidate}
- Tool use: {tooluse_candidate}
- Memory: {memory_candidate}

Previously tested combinations and performance:
{tested_cases[-10:]}  # Last 10 results

Current best agent: {current_agent}

Suggest a NEW combination to improve performance by considering:
1. Module-task matching
2. Previous performance patterns

Output ONLY in this exact format (no other text):
{{"planning": "<choice>", "reasoning": "<choice>", "tooluse": "<choice>", "memory": "<choice>"}}'''

    try:
        response = llm_response(prompt=prompt, model=None, temperature=0.3)
        # Parse response
        import re
        import ast
        match = re.search(r'\{[^{}]+\}', response)
        if match:
            agent = ast.literal_eval(match.group())
        else:
            agent = current_agent.copy()
    except Exception as e:
        print(f"Recombination error: {e}")
        agent = current_agent.copy()

    planning = agent.get('planning', current_agent['planning'])
    reasoning = agent.get('reasoning', current_agent['reasoning'])
    tooluse = agent.get('tooluse', current_agent['tooluse'])
    memory = agent.get('memory', current_agent['memory'])

    # Create 4 variants, each changing one module
    agent1 = {
        'planning': planning,
        'reasoning': current_agent['reasoning'],
        'tooluse': current_agent['tooluse'],
        'memory': current_agent['memory']
    }
    agent2 = {
        'planning': current_agent['planning'],
        'reasoning': reasoning,
        'tooluse': current_agent['tooluse'],
        'memory': current_agent['memory']
    }
    agent3 = {
        'planning': current_agent['planning'],
        'reasoning': current_agent['reasoning'],
        'tooluse': tooluse,
        'memory': current_agent['memory']
    }
    agent4 = {
        'planning': current_agent['planning'],
        'reasoning': current_agent['reasoning'],
        'tooluse': current_agent['tooluse'],
        'memory': memory
    }

    return [agent1, agent2, agent3, agent4]


if __name__ == "__main__":
    # Test recombination
    current = {'planning': 'None', 'reasoning': 'IO', 'tooluse': 'None', 'memory': 'None'}
    planning_cands = {'None': 'No planning', 'IO': 'Direct output', 'GAIA': 'GAIA-specific'}
    reasoning_cands = {'IO': 'Direct', 'COT': 'Chain of thought', 'ReAct': 'ReAct style'}
    tooluse_cands = {'None': 'No tooluse', 'Selection': 'LLM selection'}
    memory_cands = {'None': 'No memory', 'DILU': 'Trajectory storage'}
    tested = [{'planning': 'None', 'reasoning': 'IO', 'tooluse': 'None', 'memory': 'None', 'performance': 0.4}]

    results = recombination(
        GAIA_TASK_DESCRIPTION,
        current,
        planning_cands,
        reasoning_cands,
        tooluse_cands,
        memory_cands,
        tested
    )

    for r in results:
        print(r)
