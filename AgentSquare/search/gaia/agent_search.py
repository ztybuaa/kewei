"""
GAIA Agent Search
Main program for searching optimal agent configurations through evolution and recombination.
"""
import re
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Any

SEARCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = SEARCH_DIR.parents[1]
GAIA_TASK_DIR = REPO_ROOT / "tasks" / "gaia"

# 直接执行本文件时，任务实现不在 Python 默认搜索路径中。
if str(GAIA_TASK_DIR) not in sys.path:
    sys.path.insert(0, str(GAIA_TASK_DIR))

if __package__:
    from .utils import save_json, load_json
    from .recombination import recombination, GAIA_TASK_DESCRIPTION
    from .module_evolution import evolution
    from .module_predictor import predict_performance
else:  # 支持 `python3 search/gaia/agent_search.py`
    from utils import save_json, load_json
    from recombination import recombination, GAIA_TASK_DESCRIPTION
    from module_evolution import evolution
    from module_predictor import predict_performance


def load_modules_from_json(filename: str):
    """Load module information from JSON file."""
    modules = load_json(filename)
    candidates = {m["name"]: m["thought"] for m in modules}
    archive = modules
    return candidates, archive


def write_test_module(module_type: str, module_code: str) -> None:
    """
    Write test module to corresponding file.
    Following ALFWorld's approach for dynamic module testing.
    Includes validation to ensure evolved code is syntactically correct
    and has compatible __init__ signature.

    Args:
        module_type: Module type (planning, reasoning, tooluse, memory)
        module_code: Module code to write
    """
    import ast

    module_file = GAIA_TASK_DIR / f"gaia_{module_type}_modules.py"
    base_class = f"{module_type.capitalize()}Base"
    test_class = f"{module_type.capitalize()}Test"

    if module_code == "pass":
        code_to_write = f'\n\nclass {test_class}({base_class}):\n    pass\n'
    else:
        # Replace class name with Test class name
        modified_code = re.sub(
            r'class \w+\(.*Base\)',
            f'class {test_class}({base_class})',
            module_code.replace("'\n'", "'\\n'").replace(":\n'", ":\\n'")
        )
        code_to_write = '\n\n' + modified_code

    # Validate syntax before writing
    try:
        # Read existing file + new code to check full syntax
        with module_file.open('r', encoding='utf-8') as f:
            existing_code = f.read()
        ast.parse(existing_code + code_to_write)
    except SyntaxError as e:
        raise ValueError(f"Evolved {test_class} has invalid syntax: {e}") from e

    with module_file.open('a', encoding='utf-8') as f:
        f.write(code_to_write)

    print(f"    Written {test_class} to {module_file}")


def remove_test_module(module_type: str) -> None:
    """
    Remove test module from file.

    Args:
        module_type: Module type
    """
    module_file = GAIA_TASK_DIR / f"gaia_{module_type}_modules.py"
    test_class = f"{module_type.capitalize()}Test"

    try:
        with module_file.open('r', encoding='utf-8') as f:
            lines = f.readlines()

        # Find the start of test class
        start_idx = -1
        for i, line in enumerate(lines):
            if f'class {test_class}' in line:
                start_idx = i
                break

        if start_idx != -1:
            # Remove from start_idx to end (test class is always appended at end)
            lines = lines[:start_idx]
            with module_file.open('w', encoding='utf-8') as f:
                f.writelines(lines)
            print(f"    Removed {test_class} from {module_file}")
    except OSError as e:
        raise RuntimeError(f"Failed to remove {test_class} from {module_file}: {e}") from e


def cleanup_test_modules() -> None:
    """Clean up all test modules."""
    for module_type in ['planning', 'reasoning', 'tooluse', 'memory']:
        remove_test_module(module_type)


def run_benchmark(agent: Dict[str, str], n: int = 10, subset: str = "2023_level2", max_steps: int = 20, start_index: int = 0, indices: List[int] = None) -> float:
    """
    Test agent performance on GAIA benchmark.

    Args:
        agent: Agent configuration
        n: Number of test samples (ignored if indices is provided)
        subset: Dataset subset (2023_level1, 2023_level2, 2023_level3)
        max_steps: Maximum steps per question
        start_index: Starting index for test samples (ignored if indices is provided)
        indices: Specific question indices to test (if provided, n and start_index are ignored)

    Returns:
        Accuracy score
    """
    from gaia_run_agentsquare import run_gaia_agentsquare

    if indices is None:
        indices = list(range(start_index, start_index + n))

    return run_gaia_agentsquare(
        model="deepseek-chat",
        planning=agent['planning'].lower(),
        reasoning=agent['reasoning'].lower(),
        tooluse=agent['tooluse'].lower(),
        memory=agent['memory'].lower(),
        subset=subset,
        max_samples=None,
        max_steps=max_steps,
        dataset_indices=indices,
    )


def load_question_classification() -> Dict:
    """Load question classification from JSON file."""
    classification_file = GAIA_TASK_DIR / 'gaia_question_classification.json'
    if not classification_file.is_file():
        raise FileNotFoundError(f"GAIA question classification not found: {classification_file}")
    return load_json(str(classification_file))


def get_indices_by_type(question_type: str, level: str = None) -> List[int]:
    """
    Get question indices by type.

    Args:
        question_type: Question type (e.g., 'Text-Math', 'MM-Image', 'File-PDF')
        level: Optional level filter ('Level1', 'Level2', 'Level3', or None for all)

    Returns:
        List of question indices
    """
    classification = load_question_classification()
    if not classification:
        raise ValueError(f"GAIA question classification is empty: {GAIA_TASK_DIR}")

    indices = []

    if level:
        # Get indices from specific level
        level_data = classification.get(level, {})
        if question_type in level_data:
            indices = level_data[question_type]
    else:
        # Get indices from all levels (use 'all_types' if available)
        if 'all_types' in classification and question_type in classification['all_types']:
            indices = classification['all_types'][question_type]
        else:
            # Aggregate from all levels
            for lvl in ['Level1', 'Level2', 'Level3']:
                level_data = classification.get(lvl, {})
                if question_type in level_data:
                    indices.extend(level_data[question_type])

    return sorted(indices)


def agent_search(num_iterations: int = 5, samples_per_test: int = 10, subset: str = "2023_level2", max_steps: int = 20, start_index: int = 0, init_agent: Dict[str, str] = None, indices: List[int] = None, question_type: str = None):
    """
    Implement AgentSquare search for GAIA benchmark.

    Args:
        num_iterations: Number of search iterations
        samples_per_test: Number of samples per benchmark test (ignored if indices is provided)
        subset: Dataset subset (2023_level1, 2023_level2, 2023_level3, or 2023_all)
        max_steps: Maximum steps per question
        start_index: Starting index for test samples (ignored if indices is provided)
        init_agent: Initial agent configuration (for resuming from previous search)
        indices: Specific question indices to test
        question_type: Question type to filter (e.g., 'Text-Math', 'MM-Image')

    Process:
    1. Start with initial agent (or resume from previous)
    2. Generate new agents through module evolution
    3. Test new agents, update if performance improves
    4. Generate new agents through recombination
    5. Predict performance, test best candidate
    6. Repeat
    """
    print("=" * 60)
    print("GAIA Agent Search")
    print("=" * 60)

    # 确定要测试的题号
    if indices is not None:
        test_indices = indices
        print(f"\n[Mode] Testing specific indices: {test_indices}")
    elif question_type:
        # 根据题目类型获取题号
        level_map = {
            "2023_level1": "Level1",
            "2023_level2": "Level2",
            "2023_level3": "Level3",
            "2023_all": None
        }
        level = level_map.get(subset)
        test_indices = get_indices_by_type(question_type, level)
        if not test_indices:
            print(f"[Error] No questions found for type '{question_type}' in {subset}")
            return None, 0.0
        print(f"\n[Mode] Testing question type '{question_type}': {len(test_indices)} questions")
        print(f"  Indices: {test_indices}")
    else:
        test_indices = None  # Will use start_index + samples_per_test

    try:
        # Load module archives
        search_dir = SEARCH_DIR

        candidates_planning, archive_planning = load_modules_from_json(
            search_dir / 'planning_modules.json')
        candidates_reasoning, archive_reasoning = load_modules_from_json(
            search_dir / 'reasoning_modules.json')
        candidates_tooluse, archive_tooluse = load_modules_from_json(
            search_dir / 'tooluse_modules.json')
        candidates_memory, archive_memory = load_modules_from_json(
            search_dir / 'memory_modules.json')

        candidates = {
            'planning': candidates_planning,
            'reasoning': candidates_reasoning,
            'tooluse': candidates_tooluse,
            'memory': candidates_memory
        }

        archives = {
            'planning': archive_planning,
            'reasoning': archive_reasoning,
            'tooluse': archive_tooluse,
            'memory': archive_memory
        }

        # Initialize - use provided init_agent or default (use more complex defaults for better starting point)
        if init_agent:
            current_agent = init_agent.copy()
            print(f"\n[Resume] Starting from previous agent: {current_agent}")
        else:
            # 默认使用更复杂的配置作为起点，通常效果更好
            current_agent = {
                'planning': 'GAIA',      # GAIA 规划模块
                'reasoning': 'ReAct',    # ReAct 推理（效果通常最好）
                'tooluse': 'IO',         # 简单工具选择
                'memory': 'DILU'         # DILU 记忆
            }

        # Initial test
        if test_indices:
            print(f"\n[Initial Test] subset={subset}, indices={test_indices[:5]}... ({len(test_indices)} total)")
        else:
            print(f"\n[Initial Test] subset={subset}, samples={samples_per_test}, start_index={start_index}")
        initial_perf = run_benchmark(current_agent, samples_per_test, subset=subset, max_steps=max_steps, start_index=start_index, indices=test_indices)
        print(f"Initial agent performance: {initial_perf:.3f}")

        tested_cases = [{
            **current_agent,
            'performance': initial_perf
        }]

        current_performance = initial_perf
        best_performances = [current_performance]

        # Output directory
        output_dir = search_dir / 'agent_search_output'
        output_dir.mkdir(exist_ok=True)

        # Search iterations
        for iteration in range(num_iterations):
            print(f"\n{'='*60}")
            print(f"Iteration {iteration + 1}/{num_iterations}")
            print(f"{'='*60}")

            # 1. Module Evolution Phase
            # 生成新模块并动态测试（参考 ALFWorld 实现）
            print("\n[Module Evolution Phase]")

            evolution_agents = []
            try:
                evolution_results = evolution(
                    current_agent,
                    archives['planning'],
                    archives['reasoning'],
                    archives['tooluse'],
                    archives['memory']
                )

                evolution_agents = evolution_results[0]
                new_modules = {
                    'planning': evolution_results[1],
                    'reasoning': evolution_results[2],
                    'memory': evolution_results[3],
                    'tooluse': evolution_results[4]
                }

                # 写入新模块代码用于测试
                for module_type in ['planning', 'reasoning', 'tooluse', 'memory']:
                    module = new_modules.get(module_type, {})
                    if module.get('code'):
                        write_test_module(module_type, module['code'])
                        print(f"  New {module_type} module: {module.get('name', 'Unknown')}")

            except Exception as e:
                print(f"  Evolution failed: {e}")
                traceback.print_exc()
                evolution_agents = []

            # 同时生成一些已有模块的随机组合（增加探索量）
            import random
            # 只保留真正实现的模块
            existing_planning = ['None', 'IO', 'DEPS', 'GAIA']
            existing_reasoning = ['IO', 'COT', 'ReAct', 'DILU', 'TOT', 'SelfRefine', 'COTSC']
            existing_tooluse = ['None', 'IO', 'Former', 'AnyTool']  # 真正有用的 ToolUse
            existing_memory = ['None', 'DILU', 'Generative', 'TP', 'Voyager']

            random_agents = []
            # 生成更多随机配置（12个以增加探索）
            for _ in range(12):
                agent = {
                    'planning': random.choice(existing_planning),
                    'reasoning': random.choice(existing_reasoning),
                    'tooluse': random.choice(existing_tooluse),  # 也随机选择 ToolUse
                    'memory': random.choice(existing_memory)
                }
                if agent not in random_agents and agent != current_agent:
                    random_agents.append(agent)

            print(f"  Also testing {len(random_agents)} random configurations from existing modules")

            # 2. Test evolved agents (使用 'test' 模块名)
            print("\n[Testing Evolved Agents]")
            for agent in evolution_agents:
                # 不再跳过有 tooluse 的配置，允许测试所有模块组合

                # 将新模块名替换为 'test'
                test_agent = agent.copy()
                for module_type in ['planning', 'reasoning', 'tooluse', 'memory']:
                    module_name = test_agent.get(module_type, 'None')
                    # 检查是否是新生成的模块（不在已有模块列表中）
                    if module_type == 'planning' and module_name.lower() not in ['none', 'io', 'deps', 'gaia', 'openagi', 'voyager']:
                        test_agent[module_type] = 'test'
                    elif module_type == 'reasoning' and module_name.lower() not in ['io', 'cot', 'cotsc', 'tot', 'react', 'selfrefine', 'dilu', 'stepback']:
                        test_agent[module_type] = 'test'
                    elif module_type == 'tooluse' and module_name.lower() not in ['none', 'io', 'former', 'anytool']:
                        test_agent[module_type] = 'test'
                    elif module_type == 'memory' and module_name.lower() not in ['none', 'dilu', 'voyager', 'tp', 'generative']:
                        test_agent[module_type] = 'test'

                print(f"  Testing: {agent} -> {test_agent}")
                try:
                    perf = run_benchmark(test_agent, samples_per_test, subset=subset, max_steps=max_steps, start_index=start_index, indices=test_indices)
                    print(f"  Performance: {perf:.3f}")

                    tested_cases.append({**agent, 'performance': perf})

                    if perf > current_performance:
                        current_agent = agent.copy()
                        current_performance = perf
                        print(f"  ** New best! **")
                except Exception as e:
                    print(f"  Test failed: {e}")

            # Clean up test modules
            cleanup_test_modules()

            # 3. Test random agents from existing modules
            print("\n[Testing Random Agents]")
            for agent in random_agents:
                agent_key = tuple(agent[name] for name in ('planning', 'reasoning', 'tooluse', 'memory'))
                tested_keys = {
                    tuple(t[name] for name in ('planning', 'reasoning', 'tooluse', 'memory'))
                    for t in tested_cases
                }
                if agent_key in tested_keys:
                    print(f"  Skipping (already tested): {agent}")
                    continue

                print(f"  Testing: {agent}")
                perf = run_benchmark(agent, samples_per_test, subset=subset, max_steps=max_steps, start_index=start_index, indices=test_indices)
                print(f"  Performance: {perf:.3f}")

                tested_cases.append({**agent, 'performance': perf})

                if perf > current_performance:
                    current_agent = agent.copy()
                    current_performance = perf
                    print(f"  ** New best! **")

            # 3. Recombination (使用已有模块)
            print("\n[Recombination Phase]")

            # 只使用已有模块（包括 tooluse）
            valid_planning = {'none', 'io', 'deps', 'gaia'}
            valid_reasoning = {'io', 'cot', 'cotsc', 'tot', 'selfrefine', 'dilu', 'react'}
            valid_tooluse = {'none', 'io', 'former', 'anytool'}
            valid_memory = {'none', 'dilu', 'generative', 'tp', 'voyager'}

            try:
                recomb_agents = recombination(
                    GAIA_TASK_DESCRIPTION,
                    current_agent,
                    candidates['planning'],
                    candidates['reasoning'],
                    candidates['tooluse'],
                    candidates['memory'],
                    tested_cases
                )

                # 过滤：只保留使用已有模块的配置（包括 tooluse）
                valid_agents = []
                for a in recomb_agents:
                    if (a['planning'].lower() in valid_planning and
                        a['reasoning'].lower() in valid_reasoning and
                        a['memory'].lower() in valid_memory and
                        a['tooluse'].lower() in valid_tooluse):  # 允许有效的 tooluse
                        valid_agents.append(a)
                    else:
                        print(f"  Skipping invalid: {a}")
                recomb_agents = valid_agents

            except Exception as e:
                print(f"  Recombination failed: {e}")
                recomb_agents = []

            # 4. Predict performance
            if recomb_agents:
                print("\n[Predicting Recombined Agent Performance]")
                try:
                    predicted_scores = predict_performance(candidates, archives, recomb_agents)
                    best_idx = predicted_scores.index(max(predicted_scores))
                    top_agent = recomb_agents[best_idx]

                    print(f"  Best predicted: {top_agent}")
                    print(f"  Predicted score: {predicted_scores[best_idx]:.3f}")

                    # 5. Test best predicted
                    perf = run_benchmark(top_agent, samples_per_test, subset=subset, max_steps=max_steps, start_index=start_index, indices=test_indices)
                    print(f"  Actual performance: {perf:.3f}")

                    tested_cases.append({**top_agent, 'performance': perf})

                    if perf > current_performance:
                        current_agent = top_agent.copy()
                        current_performance = perf
                        print(f"  ** New best! **")

                except Exception as e:
                    print(f"  Prediction/test failed: {e}")

            # Record iteration results
            best_performances.append(current_performance)

            # Save intermediate results
            save_json(current_agent, output_dir / f'current_agent_iter_{iteration}.json')
            save_json(tested_cases, output_dir / f'tested_cases_iter_{iteration}.json')

            print(f"\n[Iteration {iteration + 1} Summary]")
            print(f"  Current best agent: {current_agent}")
            print(f"  Current best performance: {current_performance:.3f}")

        # Final results
        print("\n" + "=" * 60)
        print("Search Complete")
        print("=" * 60)
        print(f"Best agent: {current_agent}")
        print(f"Best performance: {current_performance:.3f}")
        print(f"Total configurations tested: {len(tested_cases)}")

        # Save final results
        save_json({
            'best_agent': current_agent,
            'best_performance': current_performance,
            'all_tested': tested_cases,
            'performance_history': best_performances
        }, output_dir / 'final_results.json')

        return current_agent, current_performance

    except Exception as e:
        print(f"Search error: {e}")
        traceback.print_exc()
        return None, 0.0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GAIA Agent Search")
    parser.add_argument("--iterations", type=int, default=5, help="Number of search iterations")
    parser.add_argument("--samples", type=int, default=10, help="Samples per benchmark test")
    parser.add_argument("--subset", type=str, default="2023_level2",
                        choices=["2023_level1", "2023_level2", "2023_level3", "2023_all"],
                        help="Dataset subset to use for evaluation")
    parser.add_argument("--max_steps", type=int, default=20, help="Max steps per question")

    # 增量式搜索参数
    parser.add_argument("--start_index", type=int, default=0,
                        help="Starting index for test samples (e.g., 0, 10, 20)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from previous best agent in final_results.json")
    parser.add_argument("--init_planning", type=str, default=None,
                        help="Initial planning module (overrides default)")
    parser.add_argument("--init_reasoning", type=str, default=None,
                        help="Initial reasoning module (overrides default)")
    parser.add_argument("--init_tooluse", type=str, default=None,
                        help="Initial tooluse module (overrides default)")
    parser.add_argument("--init_memory", type=str, default=None,
                        help="Initial memory module (overrides default)")

    # 按题号列表或题目类型运行
    parser.add_argument("--indices", type=str, default=None,
                        help="Comma-separated list of question indices (e.g., '4,6,9,16,18')")
    parser.add_argument("--question_type", type=str, default=None,
                        choices=["Text-Math", "Text-MultiHop", "Text-General", "Text-Factual", "Text-WebSearch",
                                 "File-Spreadsheet", "File-PDF", "File-Document", "File-Code",
                                 "MM-Image", "MM-Audio"],
                        help="Question type to test (uses gaia_question_classification.json)")

    args = parser.parse_args()

    # 解析 indices 参数
    indices = None
    if args.indices:
        try:
            indices = [int(x.strip()) for x in args.indices.split(',')]
            print(f"[Input] Parsed indices: {indices}")
        except ValueError:
            print(f"[Error] Invalid indices format: {args.indices}")
            print("  Expected format: '4,6,9,16,18'")
            sys.exit(1)

    # 构建初始配置
    init_agent = None
    if args.resume:
        # 从上次结果恢复
        results_file = SEARCH_DIR / 'agent_search_output' / 'final_results.json'
        if results_file.exists():
            prev_results = load_json(str(results_file))
            init_agent = prev_results.get('best_agent')
            print(f"[Resume] Loading previous best agent: {init_agent}")
        else:
            print(f"[Warning] No previous results found at {results_file}")

    if args.init_planning or args.init_reasoning or args.init_tooluse or args.init_memory:
        # 使用命令行指定的初始配置
        init_agent = {
            'planning': args.init_planning or 'None',
            'reasoning': args.init_reasoning or 'IO',
            'tooluse': args.init_tooluse or 'None',
            'memory': args.init_memory or 'None'
        }
        print(f"[Init] Using specified initial agent: {init_agent}")

    agent_search(
        num_iterations=args.iterations,
        samples_per_test=args.samples,
        subset=args.subset,
        max_steps=args.max_steps,
        start_index=args.start_index,
        init_agent=init_agent,
        indices=indices,
        question_type=args.question_type
    )
