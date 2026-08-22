"""
GAIA Module Performance Predictor
Predicts agent performance based on module combination.
"""
import json
from pathlib import Path
from typing import Dict, List

if __package__:
    from .utils import llm_response, load_json
else:
    from utils import llm_response, load_json


SEARCH_DIR = Path(__file__).resolve().parent
GAIA_RESULTS_DIR = SEARCH_DIR.parents[1] / "tasks" / "gaia" / "results"


def predict_performance(
    candidates: Dict[str, Dict[str, str]],
    archives: Dict[str, List[Dict]],
    agents: List[Dict[str, str]]
) -> List[float]:
    """
    Predict performance of agent configurations.

    Args:
        candidates: Module candidates by type
        archives: Module archives by type with code
        agents: List of agent configurations to predict

    Returns:
        List of predicted performance scores
    """
    # Try to load historical results if available
    golden_cases = []
    try:
        # Look for existing GAIA results
        result_files = sorted(GAIA_RESULTS_DIR.glob('gaia_*.json'), reverse=True)
        for rf in result_files[:5]:  # Use up to 5 recent results
            data = load_json(rf)
            if 'accuracy' in data and 'config' in data:
                case = {
                    'planning': data['config'].get('planning', 'None'),
                    'reasoning': data['config'].get('reasoning', 'IO'),
                    'tooluse': data['config'].get('tooluse', 'None'),
                    'memory': data['config'].get('memory', 'None'),
                    'performance': data['accuracy']
                }
                golden_cases.append(case)
    except Exception:
        pass

    # Build agent descriptions
    agent_descriptions = []
    for agent in agents:
        desc = f"Planning: {agent['planning']}, Reasoning: {agent['reasoning']}, "
        desc += f"Tooluse: {agent['tooluse']}, Memory: {agent['memory']}"
        agent_descriptions.append(desc)

    # Build prediction prompt
    prompt = f"""You are a performance estimator for GAIA benchmark agents.

GAIA is a question-answering benchmark requiring:
- Web search and information retrieval
- Multi-step reasoning
- Mathematical calculations
- File processing

Available modules:
- Planning: {list(candidates.get('planning', {}).keys())}
- Reasoning: {list(candidates.get('reasoning', {}).keys())}
- Tooluse: {list(candidates.get('tooluse', {}).keys())}
- Memory: {list(candidates.get('memory', {}).keys())}

Historical performance data:
{json.dumps(golden_cases[-10:], indent=2) if golden_cases else 'No historical data'}

Predict performance (0.0-1.0) for these agent configurations:
{json.dumps(agent_descriptions, indent=2)}

Output JSON format:
{{"predictions": [
    {{"config": "agent description", "performance": 0.XX}},
    ...
]}}"""

    try:
        response = llm_response(prompt=prompt, model=None, temperature=0.1, json_mode=True)
        result = json.loads(response)
        predictions = result.get('predictions', [])

        # Extract performance values
        scores = []
        for i, agent_desc in enumerate(agent_descriptions):
            if i < len(predictions):
                try:
                    score = float(predictions[i].get('performance', 0.5))
                except:
                    score = 0.5
            else:
                score = 0.5
            scores.append(min(max(score, 0.0), 1.0))  # Clamp to [0, 1]

        return scores

    except Exception as e:
        print(f"Prediction error: {e}")
        # Return default scores
        return [0.5] * len(agents)


if __name__ == "__main__":
    # Test predictor
    candidates = {
        'planning': {'None': 'No planning', 'IO': 'Direct output'},
        'reasoning': {'IO': 'Direct', 'COT': 'Chain of thought'},
        'tooluse': {'None': 'No tooluse'},
        'memory': {'None': 'No memory', 'DILU': 'Trajectory storage'}
    }

    agents = [
        {'planning': 'None', 'reasoning': 'IO', 'tooluse': 'None', 'memory': 'None'},
        {'planning': 'IO', 'reasoning': 'COT', 'tooluse': 'None', 'memory': 'DILU'}
    ]

    scores = predict_performance(candidates, {}, agents)
    print("Predicted scores:", scores)
