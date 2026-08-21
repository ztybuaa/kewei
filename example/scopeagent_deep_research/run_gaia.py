#!/usr/bin/env python
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Portions of this file are modifications by OPPO PersonalAI Team.
# Licensed under the Apache License, Version 2.0.

import argparse
import json
import multiprocessing as mp
import os
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
import logging
from queue import Empty
import datasets
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import login
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=True)

from scripts.reformulator import prepare_response
from scripts.searcher import SearchTool
from scripts.run_agents import (
    get_single_file_description,
    get_zip_description,
)
from scripts.text_inspector_tool import TextInspectorTool
from scripts.audio_inspector_tool import AudioInspectorTool
from scripts.visual_inspector_tool import VisualInspectorTool
from scripts.async_web_crawler import (
    CrawlerReadTool,
    CrawlerArchiveSearchTool,
    SimpleCrawler,
)
from scripts.automodel import get_api_model, process_selected_tasks_param, prepare_model_kwargs

from scopeagent.memory import ActionStep, PlanningStep, TaskStep
from tqdm import tqdm

from scopeagent import (
    CodeAgent,
    Model,
    ToolCallingAgent,
)

AUTHORIZED_IMPORTS = [
    "requests",
    "zipfile",
    "os",
    "pandas",
    "numpy",
    "sympy",
    "json",
    "bs4",
    "pubchempy",
    "xml",
    "yahoo_finance",
    "Bio",
    "sklearn",
    "scipy",
    "pydub",
    "io",
    "PIL",
    "chess",
    "PyPDF2",
    "pptx",
    "torch",
    "datetime",
    "fractions",
    "csv",
    "random",
    "re",
    "sys",
    "shutil"
]


login(os.getenv("HF_TOKEN"))

logger = logging.getLogger(__name__)

jsonl_lock = threading.Lock()

logger.warning("Make sure you deactivated Tailscale VPN, else some URLs will be blocked!")
custom_role_conversions = {"tool-call": "assistant", "tool-response": "user"}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--model_id", type=str, default="gpt-4.1")
    parser.add_argument("--model_id_search", type=str, default="gpt-4.1")
    parser.add_argument("--run_name", type=str, default="init_run")
    parser.add_argument("--debug", default=False, action="store_true")
    # infer params
    parser.add_argument('--planning_interval', type=int, default=1, help='Number of rollouts per state.')
    parser.add_argument("--max_steps", type=int, default=12, help="Maximum number of steps for ReAct agent.")
    parser.add_argument("--temperature", default=None, type=float, help= "The temperature for llm generation.")
    parser.add_argument('--top_p', default=None, type=float, help="The top_p for llm generation.")
    parser.add_argument('--reflection', action='store_true', default=False, help='Enable reflection')
    # data selection
    parser.add_argument("--split", type=str, default="validation", choices=['validation','test'])
    parser.add_argument("--level", type=str, default="all", choices=["all", "1", "2", "3"])
    parser.add_argument("--selected-tasks", default=None, nargs='*', help="Tasks to run: specify single or multiple indices (--selected-tasks 1 or --selected-tasks 1 2 5), a single task ID, or a path to a text file with one task ID per line")
    # search params
    parser.add_argument('--search_tool_reflection', action='store_true', default=False, help='Enable search tool reflection')
    # plan params
    parser.add_argument('--subtask', action='store_true', default=False, help='Enable subtask')
    parser.add_argument('--static_plan', action='store_true', default=False, help='Use static plan')
    parser.add_argument('--dynamic_update_plan', action='store_true', default=False, help='Use dynamic update plan')
    # memory params
    parser.add_argument('--summary', action='store_true', default=False, help='Summarize the current step memory')
    parser.add_argument('--use_long_term_memory', action='store_true', default=False, help='Use long-term memory')
    parser.add_argument('--retrieve_key_memory', action='store_true', default=False, help='Retrieve key memory')
    parser.add_argument('--task-timeout-seconds', type=int, default=3 * 60 * 60, help='Timeout for a single task.')
    parser.add_argument('--progress-log-interval-seconds', type=int, default=30 * 60, help='How often to log run progress.')
    parser.add_argument('--monitor-poll-seconds', type=float, default=5.0, help='Polling interval for task supervision.')

    return parser.parse_args()


def _propagate_model_id_to_env(args):
    """将命令行指定的模型 id 传播到环境变量，供验证和其他组件复用。

    这主要是为了让 verify_function 等仍通过 OPENAI API 客户端调用的模块
    能够使用与你当前运行 GAIA 时相同的模型，而不是默认的 gpt-4.1，
    从而避免在 Paratera 环境下出现 401。
    """
    # 只在未显式设置时才写入，避免覆盖用户已有配置。
    if not os.getenv("OPENAI_MODEL_ID"):
        # 优先使用 manager 模型，其次 search 模型。
        os.environ["OPENAI_MODEL_ID"] = args.model_id or args.model_id_search

def load_gaia_dataset(args):
    eval_ds = datasets.load_dataset("gaia-benchmark/GAIA", "2023_all", trust_remote_code=True)[args.split]
    eval_ds = eval_ds.rename_columns({"Question": "question", "Final answer": "true_answer", "Level": "task"})

    def preprocess_file_paths(row):
        if len(row["file_name"]) > 0:
            row["file_name"] = f"data/gaia/{args.split}/" + row["file_name"]
        return row

    eval_ds = eval_ds.map(preprocess_file_paths)
    eval_df = pd.DataFrame(eval_ds)
    return eval_df

def create_agent_hierarchy(model: Model, model_search: Model, args, debug=False):
    crawler = SimpleCrawler(serpapi_key=os.getenv("SERP_API_KEY"))
    text_limit = 100000

    # 搜索源配置：
    # - 你的网络目前访问 Wikipedia 会被 reset（curl 也连不上），
    #   所以先关闭 wiki_search，避免频繁 104 报错；
    # - 只保留 google，一律通过 Serper.dev 或 SerpAPI 完成搜索。
    # 如需恢复其它源，可以把 'wiki' / 'duckduckgo' 等再加回来。
    # search_types = ['wiki', 'google', 'baidu', 'bing', 'duckduckgo']
    search_types = ['google']
    # 将 search agent 的模型传递给 SearchTool，用于其内部的 SearchReflector，
    search_tools = [SearchTool(search_type=st,
                               reflection=args.search_tool_reflection,
                               reflection_model=model_search) for st in search_types]

    WEB_TOOLS = [
        CrawlerReadTool(crawler),
        CrawlerArchiveSearchTool(crawler),
        TextInspectorTool(model, text_limit),
    ]
    WEB_TOOLS += search_tools

    text_webbrowser_agent = ToolCallingAgent(
        model=model_search,
        tools=WEB_TOOLS,
        max_steps=args.max_steps,
        verbosity_level=2,
        planning_interval=args.planning_interval,
        name="search_agent",
        description="""A team member that will search the internet to answer your question.
    Ask him for all your questions that require browsing the web.
    Provide him as much context as possible, in particular if you need to search on a specific timeframe!
    And don't hesitate to provide him with a complex search task, like finding a difference between two webpages.
    Your request must be a real sentence, not a google search! Like "Find me this information (...)" rather than a few keywords.
    """,
        provide_run_summary=True,
        debug=debug,
        static_plan=args.static_plan,
        dynamic_update_plan=args.dynamic_update_plan,
        reflection=args.reflection,
    )
    text_webbrowser_agent.prompt_templates["managed_agent"]["task"] += """You can navigate to .txt online files.
    If a non-html page is in another format, especially .pdf or a Youtube video, use tool 'inspect_file_as_text' to inspect it.
    Additionally, if after some searching you find out that you need more information to answer the question, you can use `final_answer` with your request for clarification as argument to request for more information."""
    manager_agent = CodeAgent(
        model=model,
        tools=[VisualInspectorTool(model, text_limit), AudioInspectorTool(model, text_limit), TextInspectorTool(model, text_limit)],
        max_steps=args.max_steps,
        verbosity_level=2,
        additional_authorized_imports=AUTHORIZED_IMPORTS,
        planning_interval=args.planning_interval,
        managed_agents=[text_webbrowser_agent],
        debug=debug,
        subtask=args.subtask,
        static_plan=args.static_plan,
        dynamic_update_plan=args.dynamic_update_plan,
        reflection=args.reflection,
        summary=args.summary,
        use_long_term_memory=args.use_long_term_memory,
        retrieve_key_memory=args.retrieve_key_memory,
    )
    return manager_agent

def append_answer(entry: dict, jsonl_file: str, file_lock) -> None:
    jsonl_file = Path(jsonl_file)
    jsonl_file.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(entry) + "\n"
    with file_lock:
        with open(jsonl_file, "a", encoding="utf-8") as fp:
            fp.write(data)
    assert os.path.exists(jsonl_file), "File not found!"
    logger.info("Answer exported to file: {}".format(jsonl_file.resolve()))


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def build_augmented_question(
    example: dict,
    visual_inspection_tool=None,
    document_inspection_tool=None,
    audio_inspection_tool=None,
):
    augmented_question = """You have one question to answer. It is paramount that you provide a correct answer.
Give it all you can: I know for a fact that you have access to all the relevant tools to solve it and find the correct answer (the answer does exist).
Failure or 'I cannot answer' or 'None found' will not be tolerated, success will be rewarded.
Run verification steps if that's needed, you must make sure you find the correct answer!
Here is the task:
""" + example["question"]

    if example["file_name"]:
        if (
            visual_inspection_tool is not None
            and document_inspection_tool is not None
            and audio_inspection_tool is not None
        ):
            if ".zip" in example["file_name"]:
                prompt_use_files = "\n\nTo solve the task above, you will have to use these attached files:\n"
                prompt_use_files += get_zip_description(
                    example["file_name"],
                    example["question"],
                    visual_inspection_tool,
                    document_inspection_tool,
                    audio_inspection_tool,
                )
            else:
                prompt_use_files = "\n\nTo solve the task above, you will have to use this attached file:"
                prompt_use_files += get_single_file_description(
                    example["file_name"],
                    example["question"],
                    visual_inspection_tool,
                    document_inspection_tool,
                    audio_inspection_tool,
                )
        else:
            prompt_use_files = "\n\nAttached file: " + str(example["file_name"])
        augmented_question += prompt_use_files

    return augmented_question


def build_timeout_result(example: dict, model_id: str, started_at: datetime, timeout_seconds: int) -> dict:
    ended_at = datetime.now()
    return {
        "agent_name": model_id,
        "question": example["question"],
        "augmented_question": build_augmented_question(example),
        "prediction": "TIMEOUT",
        "true_answer": example["true_answer"],
        "intermediate_steps": [],
        "parsing_error": False,
        "iteration_limit_exceeded": False,
        "agent_error": f"Task timed out after {timeout_seconds} seconds.",
        "start_time": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": ended_at.strftime("%Y-%m-%d %H:%M:%S"),
        "task_runtime_seconds": round((ended_at - started_at).total_seconds(), 2),
        "timed_out": True,
        "task": example["task"],
        "task_id": example["task_id"],
        "search_agent_actions": {},
    }


def build_crash_result(example: dict, model_id: str, started_at: datetime, error_message: str) -> dict:
    ended_at = datetime.now()
    return {
        "agent_name": model_id,
        "question": example["question"],
        "augmented_question": build_augmented_question(example),
        "prediction": None,
        "true_answer": example["true_answer"],
        "intermediate_steps": [],
        "parsing_error": False,
        "iteration_limit_exceeded": False,
        "agent_error": error_message,
        "start_time": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": ended_at.strftime("%Y-%m-%d %H:%M:%S"),
        "task_runtime_seconds": round((ended_at - started_at).total_seconds(), 2),
        "timed_out": False,
        "task": example["task"],
        "task_id": example["task_id"],
        "search_agent_actions": {},
    }

def extract_intermediate_steps(agent):

    intermediate_steps = []
    for memory_step in agent.memory.steps:
        memory_step.model_input_messages = None
        step_dict = memory_step.dict()
        if isinstance(memory_step, ActionStep):
            step_dict['step_type'] = 'action'
            step_dict.pop('model_output_message', None)
        elif isinstance(memory_step, TaskStep):
            step_dict['step_type'] = 'task'
        elif isinstance(memory_step, PlanningStep):
            step_dict['step_type'] = 'planning'
            step_dict.pop('model_output_message_facts', None)
            step_dict.pop('model_output_message_plan', None)
        else:
            step_dict['step_type'] = 'unknown'
        intermediate_steps.append(step_dict)
    return intermediate_steps

def answer_single_question(example, args, model_id, model_id_search, debug=False, retrieval=False):

    text_limit = 100000
    model_name, key, url, model_wrapper = get_api_model(model_id)
    model_name_search, key_search, url_search, model_wrapper_search = get_api_model(model_id_search)

    kwargs = prepare_model_kwargs(model_id, args)
    kwargs_search = prepare_model_kwargs(model_id_search, args)

    model = model_wrapper(
        model_name,
        custom_role_conversions=custom_role_conversions,
        max_completion_tokens=8192,
        api_key=key,
        api_base=url,
        **kwargs
    )

    model_search = model_wrapper_search(
        model_name_search,
        custom_role_conversions=custom_role_conversions,
        max_completion_tokens=8192,
        api_key=key_search,
        api_base=url_search,
        **kwargs_search
    )

    document_inspection_tool = TextInspectorTool(model, text_limit)
    audio_inspection_tool = AudioInspectorTool(model, text_limit)
    visual_inspection_tool = VisualInspectorTool(model, text_limit)

    agent = create_agent_hierarchy(model, model_search, args, debug)

    augmented_question = build_augmented_question(
        example,
        visual_inspection_tool=visual_inspection_tool,
        document_inspection_tool=document_inspection_tool,
        audio_inspection_tool=audio_inspection_tool,
    )

    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        final_result = agent.run(augmented_question)
        agent_memory = agent.write_memory_to_messages(summary_mode=True)
        final_result = prepare_response(augmented_question, agent_memory, reformulation_model=model)
        output = str(final_result)

        intermediate_steps = extract_intermediate_steps(agent)

        intermediate_steps_check = [str(step) for step in agent.memory.steps]
        parsing_error = True if any(["AgentParsingError" in step for step in intermediate_steps_check]) else False

        iteration_limit_exceeded = True if "Agent stopped due to iteration limit or time limit." in output else False
        raised_exception = False

    except Exception as e:
        logger.error(f"Error on task {example['task_id']}\n{e}")
        if 'final_result' in dir(agent) or hasattr(agent, 'memory'):
            try:
                agent_memory = agent.write_memory_to_messages(summary_mode=True)
                final_result = prepare_response(augmented_question, agent_memory, reformulation_model=model)
                output = str(final_result)
                logger.info(f"Recovered answer from failed task {example['task_id']}: {output}")
            except Exception:
                output = None
        else:
            output = None
        try:
            intermediate_steps = extract_intermediate_steps(agent)
        except Exception:
            intermediate_steps = []
        parsing_error = False
        iteration_limit_exceeded = False
        exception = e
        raised_exception = True

    end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    annotated_example = {
        "agent_name": model.model_id,
        "question": example["question"],
        "augmented_question": augmented_question,
        "prediction": output,
        "true_answer": example["true_answer"],
        "intermediate_steps": intermediate_steps,
        "parsing_error": parsing_error,
        "iteration_limit_exceeded": iteration_limit_exceeded,
        "agent_error": str(exception) if raised_exception else None,
        "start_time": start_time,
        "end_time": end_time,
        "task_runtime_seconds": round((datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S") - datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")).total_seconds(), 2),
        "timed_out": False,
        "task": example["task"],
        "task_id": example["task_id"],
        "search_agent_actions": agent.managed_agents['search_agent'].task_records,
    }
    return annotated_example


def _task_worker(example, args, model_id, model_id_search, result_queue, debug=False):
    try:
        result = answer_single_question(example, args, model_id, model_id_search, debug=debug)
        result_queue.put({"status": "ok", "result": result})
    except Exception as e:
        result_queue.put(
            {
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(),
            }
        )


def _close_queue(result_queue):
    try:
        result_queue.close()
    except Exception:
        pass
    try:
        result_queue.join_thread()
    except Exception:
        pass


def supervise_tasks(tasks_to_run, args, answers_file):
    if not tasks_to_run:
        return

    ctx = mp.get_context("fork")
    pending_tasks = list(tasks_to_run)
    active_tasks = {}
    run_start_wall = datetime.now()
    run_start_monotonic = time.monotonic()
    last_progress_log = run_start_monotonic

    progress_bar = tqdm(total=len(tasks_to_run), desc="Processing tasks")

    while pending_tasks or active_tasks:
        while pending_tasks and len(active_tasks) < args.concurrency:
            example = pending_tasks.pop(0)
            result_queue = ctx.Queue()
            process = ctx.Process(
                target=_task_worker,
                args=(example, args, args.model_id, args.model_id_search, result_queue, args.debug),
            )
            process.start()
            started_at = datetime.now()
            active_tasks[example["task_id"]] = {
                "example": example,
                "process": process,
                "queue": result_queue,
                "started_at": started_at,
                "started_monotonic": time.monotonic(),
            }

        completed_task_ids = []
        for task_id, info in list(active_tasks.items()):
            example = info["example"]
            process = info["process"]
            result_queue = info["queue"]
            started_at = info["started_at"]
            elapsed = time.monotonic() - info["started_monotonic"]

            try:
                payload = result_queue.get_nowait()
            except Empty:
                payload = None

            if payload is not None:
                if payload["status"] == "ok":
                    append_answer(payload["result"], answers_file, jsonl_lock)
                else:
                    logger.error("Task %s crashed:\n%s", task_id, payload.get("traceback", payload["error"]))
                    append_answer(
                        build_crash_result(example, args.model_id, started_at, payload["error"]),
                        answers_file,
                        jsonl_lock,
                    )
                process.join(timeout=1)
                _close_queue(result_queue)
                completed_task_ids.append(task_id)
                progress_bar.update(1)
                continue

            if not process.is_alive():
                exit_code = process.exitcode
                logger.error("Task %s exited without a result (exit_code=%s).", task_id, exit_code)
                append_answer(
                    build_crash_result(
                        example,
                        args.model_id,
                        started_at,
                        f"Task exited without returning a result (exit_code={exit_code}).",
                    ),
                    answers_file,
                    jsonl_lock,
                )
                process.join(timeout=1)
                _close_queue(result_queue)
                completed_task_ids.append(task_id)
                progress_bar.update(1)
                continue

            if elapsed > args.task_timeout_seconds:
                logger.error(
                    "Task %s exceeded timeout after %s. Marking as TIMEOUT.",
                    task_id,
                    format_duration(elapsed),
                )
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
                append_answer(
                    build_timeout_result(example, args.model_id, started_at, args.task_timeout_seconds),
                    answers_file,
                    jsonl_lock,
                )
                _close_queue(result_queue)
                completed_task_ids.append(task_id)
                progress_bar.update(1)

        for task_id in completed_task_ids:
            active_tasks.pop(task_id, None)

        now_monotonic = time.monotonic()
        if active_tasks and now_monotonic - last_progress_log >= args.progress_log_interval_seconds:
            total_runtime = format_duration(now_monotonic - run_start_monotonic)
            logger.info("Program runtime: %s. Currently running %d tasks.", total_runtime, len(active_tasks))
            for task_id, info in active_tasks.items():
                task_runtime = format_duration(now_monotonic - info["started_monotonic"])
                logger.info(
                    "Running task %s (level %s) since %s, runtime=%s",
                    task_id,
                    info["example"]["task"],
                    info["started_at"].strftime("%Y-%m-%d %H:%M:%S"),
                    task_runtime,
                )
            last_progress_log = now_monotonic

        if pending_tasks or active_tasks:
            time.sleep(args.monitor_poll_seconds)

    progress_bar.close()


def get_examples_to_answer(answers_file, eval_df, selected_tasks=None, level='all', debug=False) -> List[dict]:
    logger.info(f"Loading answers from {answers_file}...")
    try:
        answer_df = pd.read_json(answers_file, lines=True)
        done_questions = answer_df.get("task_id", []).tolist()
        logger.info(f"Found {len(done_questions)} previous results!")
    except Exception as e:
        logger.info("Error when loading records: ", e)
        logger.info("No usable records! ▶️ Starting new.")
        done_questions = []

    if level == 'all':
        filtered_df = eval_df
    else:
        filtered_df = eval_df[eval_df['task'] == level]

    if selected_tasks:
        if isinstance(selected_tasks[0], int):
            filtered_df = eval_df.iloc[selected_tasks]
        else:
            filtered_df = eval_df[eval_df['task_id'].isin(selected_tasks)]

    if debug:
        done_questions = []
    return [row.to_dict() for idx, row in filtered_df.iterrows() if row["task_id"] not in done_questions]

def main():
    args = parse_args()
    _propagate_model_id_to_env(args)
    logger.info(f"Starting run with arguments: {args}")
    answers_file = f"output/{args.split}/{args.run_name}.jsonl"

    eval_df = load_gaia_dataset(args)

    selected_tasks = process_selected_tasks_param(args.selected_tasks)
    level = args.level
    tasks_to_run = get_examples_to_answer(answers_file, eval_df, selected_tasks, level, args.debug)
    supervise_tasks(tasks_to_run, args, answers_file)


if __name__ == "__main__":
    main()
