"""GAIA Workflow - AgentSquare Framework Compatible.

This workflow follows the same structure as the root workflow.py,
adapted for GAIA's question-answering format, but adds a more
robust answer-extraction step for cases where the model never
emits a well-formed ``FINAL ANSWER: ...`` action.
"""

from typing import Tuple


def _with_tool_recommendation(task_description: str, tool_response) -> str:
    """Expose ToolUse output to Reasoning instead of only recording it."""
    if not tool_response:
        return task_description
    return (
        f"{task_description}\n\n"
        "[TOOLUSE MODULE RECOMMENDATION]\n"
        f"{tool_response}\n"
        "Use this recommendation when choosing the next action; verify that the tool and input are valid."
    )


def workflow(solver, env) -> int:
    """Execute GAIA task using solver and environment.

    Same interface as root workflow.py:
    - solver: Agent with planning, reasoning, tooluse, memory modules
    - env: Environment with step(), task_description, etc.

    Returns:
        reward (0 or 1)
    """

    if solver.planning is None:
        # No planning - direct reasoning loop
        return _run_without_planning(solver, env)
    else:
        # With planning - decompose into sub-tasks
        return _run_with_planning(solver, env)


def _run_without_planning(solver, env) -> int:
    """Run without planning module - direct ReAct loop.

    Mirrors root workflow.py structure.
    """
    consecutive_empty = 0  # Track consecutive empty actions
    MAX_CONSECUTIVE_EMPTY = 5  # Give up after this many empty actions in a row

    for i in range(1, env.max_step_number + 1):
        task_description = env.task_description

        # Tool use (if available) - set context first
        if solver.tooluse is not None:
            try:
                if hasattr(solver.tooluse, 'set_task_context'):
                    solver.tooluse.set_task_context(task_description)
                tool_response = solver.tooluse(
                    task_type=env.task_type,
                    tool_instruction=env.tool_instruction,
                    feedback_previous_tools=env.feedback_previous_tools
                )
            except Exception as e:
                print(f"[ToolUse Error] Step {i}: {e}")
                tool_response = None
        else:
            tool_response = None

        # Reasoning - generate action
        try:
            action = solver.reasoning(
                task_description=_with_tool_recommendation(task_description, tool_response),
                feedback='',
            )
        except Exception as e:
            print(f"[Reasoning Error] Step {i}: {e}")
            action = ""

        # Check for consecutive empty actions (indicates systemic LLM failure)
        if not action or not action.strip():
            consecutive_empty += 1
            if consecutive_empty >= MAX_CONSECUTIVE_EMPTY:
                print(f"[Warning] {consecutive_empty} consecutive empty actions. "
                      f"Likely systemic LLM issue. Stopping early.")
                break
        else:
            consecutive_empty = 0

        # Execute action in environment
        observation, reward, done = env.step([action, tool_response])

        print(f'Act {i}: {action[:200]}...')
        print(f'Obs {i}: {observation[:200]}...')

        if done:
            if reward == 1:
                # Success - store in memory
                if solver.memory is not None:
                    try:
                        memory_cache = env.memory_update()
                        solver.memory.store(memory_cache)
                    except Exception as e:
                        print(f"[Memory Error] {e}")
            return reward

    return 0


def _run_with_planning(solver, env) -> int:
    """Run with planning module - decompose into sub-tasks.

    Mirrors root workflow.py structure.
    """
    task_description = env.task_description
    task_type = env.task_type
    i = 0

    # Generate plan with error handling
    try:
        sub_tasks = solver.planning(
            task_type=task_type,
            task_description=task_description,
            feedback=''
        )
    except Exception as e:
        print(f"[Planning Error] Failed to generate plan: {e}")
        sub_tasks = []

    if not sub_tasks:
        raise RuntimeError("Planning module returned an empty plan")

    # Save sub_tasks to env for debugging
    env.sub_tasks = sub_tasks

    print(f"[Planning] Generated {len(sub_tasks)} sub-tasks")

    for sub_task_id in range(len(sub_tasks)):
        env.prompt_reset()

        try:
            prompt_exp = env.prompt_exp_update(sub_task_id)
        except Exception as e:
            print(f"[Planning Error] prompt_exp_update failed for sub-task {sub_task_id}: {e}")
            prompt_exp = ""

        init_prompt = env.init_prompt_update(sub_tasks, sub_task_id)

        print(f"\n[Sub-task {sub_task_id + 1}] {sub_tasks[sub_task_id].get('reasoning instruction', '')[:80]}...")

        for step in range(env.max_step_number_plan):
            if i >= env.max_step_number:
                return 0
            # Build task description first - include env.init_prompt which contains tool list
            task_description = prompt_exp + env.init_prompt + init_prompt + env.prompt

            # Tool use - set context first
            if solver.tooluse is not None:
                try:
                    if hasattr(solver.tooluse, 'set_task_context'):
                        solver.tooluse.set_task_context(task_description)
                    tool_response = solver.tooluse(
                        task_type=env.task_type,
                        tool_instruction=env.tool_instruction,
                        feedback_previous_tools=env.feedback_previous_tools
                    )
                except Exception as e:
                    print(f"[ToolUse Error] {e}")
                    tool_response = None
            else:
                tool_response = None

            # Reasoning
            try:
                action = solver.reasoning(
                    task_description=_with_tool_recommendation(task_description, tool_response),
                    feedback='',
                )
            except Exception as e:
                print(f"[Reasoning Error] {e}")
                action = ""

            # Execute
            observation, reward, done = env.step([action, tool_response])

            print(f'Act {i}: {action[:150]}...')
            print(f'Obs {i}: {observation[:150]}...')
            i += 1

            if done:
                if reward == 1:
                    if solver.memory is not None:
                        try:
                            env.memory_cache(sub_tasks, sub_task_id)
                            for memory_cache in env.memory_pool:
                                solver.memory.store(memory_cache)
                        except Exception as e:
                            print(f"[Memory Error] {e}")
                return reward

            # Check if sub-task is complete
            if env.flag(action, sub_tasks, sub_task_id):
                try:
                    env.memory_cache(sub_tasks, sub_task_id)
                except Exception as e:
                    print(f"[Memory Error] {e}")
                break

    return 0


# Extended version that returns answer as well
def workflow_with_answer(solver, env) -> Tuple[int, str]:
    """Return the explicit answer submitted through ``FINAL ANSWER``."""
    reward = workflow(solver, env)
    answer = getattr(env, "current_answer", "") or ""
    if not answer:
        answer = "UNKNOWN"
    return reward, answer
