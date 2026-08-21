#!/usr/bin/env python
"""Run GPTSwarm on a GAIA validation subset."""

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from swarm.environment.agents.gaia.tool_tot import ToolTOT
from swarm.environment.domain.gaia import question_scorer
from swarm.environment.operations.final_decision import MergingStrategy
from swarm.graph.swarm import Swarm
from swarm.utils.const import GPTSWARM_ROOT
from swarm.utils.globals import CompletionTokens, Cost, PromptTokens, Time
from swarm.utils.log import initialize_log_file, swarmlog


STRATEGIES = tuple(MergingStrategy.__members__)
CONFIG_KEYS = {
    "dataset_json",
    "dataset_files",
    "result_file",
    "llm",
    "concurrency",
    "method",
    "swarm_size",
    "strategy",
}


def positive_int(value: str | int) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run GPTSwarm on a GAIA validation subset")
    parser.add_argument("--config", type=Path, help="YAML file whose values override CLI arguments")
    parser.add_argument(
        "--dataset_json",
        type=Path,
        default=Path("datasets/gaia/level_1_val.json"),
        help="GAIA subset JSON file",
    )
    parser.add_argument(
        "--dataset_files",
        type=Path,
        default=Path("datasets/gaia/val_files"),
        help="directory containing GAIA attachments",
    )
    parser.add_argument("--result_file", type=Path, help="result JSON path (generated when omitted)")
    parser.add_argument("--llm", default="gpt-4-1106-preview", help="OpenAI-compatible model name")
    parser.add_argument("--concurrency", type=positive_int, default=1, help="concurrent samples")
    parser.add_argument("--method", choices=("single", "swarm"), default="single")
    parser.add_argument("--swarm_size", type=positive_int, default=3, help="agents in swarm mode")
    parser.add_argument("--strategy", choices=STRATEGIES, default="SelectBest")
    return parser


def apply_config(args: argparse.Namespace) -> argparse.Namespace:
    if args.config is None:
        return args

    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {args.config}")

    unknown_keys = sorted(set(config) - CONFIG_KEYS)
    if unknown_keys:
        raise ValueError(f"Unsupported configuration keys: {', '.join(unknown_keys)}")

    for key, value in config.items():
        setattr(args, key, value)
    return args


def validate_args(args: argparse.Namespace) -> argparse.Namespace:
    args.dataset_json = Path(args.dataset_json)
    args.dataset_files = Path(args.dataset_files)
    args.result_file = Path(args.result_file) if args.result_file else None
    args.concurrency = positive_int(args.concurrency)
    args.swarm_size = positive_int(args.swarm_size)

    if args.method not in {"single", "swarm"}:
        raise ValueError("method must be 'single' or 'swarm'")
    if args.strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of: {', '.join(STRATEGIES)}")
    if not args.dataset_json.is_file():
        raise FileNotFoundError(f"GAIA dataset JSON not found: {args.dataset_json}")
    if not args.dataset_files.is_dir():
        raise NotADirectoryError(f"GAIA attachment directory not found: {args.dataset_files}")
    return args


def validate_runtime_environment(args: argparse.Namespace) -> None:
    load_dotenv()
    missing = []
    if args.llm != "lmstudio" and not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if args.llm == "deepseek-chat" and not os.getenv("OPENAI_BASE_URL"):
        missing.append("OPENAI_BASE_URL")

    search_keys = ("BING_API_KEY", "SEARCHAPI_API_KEY", "GOOGLE_API_KEY")
    configured_search_keys = [name for name in search_keys if os.getenv(name)]
    if not configured_search_keys:
        missing.append("one of BING_API_KEY, SEARCHAPI_API_KEY, or GOOGLE_API_KEY")
    elif configured_search_keys == ["GOOGLE_API_KEY"] and not os.getenv("GOOGLE_CSE_ID"):
        missing.append("GOOGLE_CSE_ID")

    if missing:
        raise RuntimeError("Missing required runtime configuration: " + "; ".join(missing))


def load_dataset(dataset_json: Path, dataset_files: Path) -> list[dict[str, Any]]:
    with dataset_json.open(encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, list):
        raise ValueError(f"GAIA dataset must be a JSON list: {dataset_json}")

    required_fields = {"Question", "Final answer", "file_name"}
    missing_fields: list[str] = []
    missing_files: list[str] = []
    for index, item in enumerate(dataset):
        if not isinstance(item, dict):
            raise ValueError(f"GAIA sample {index} must be a JSON object")
        missing = sorted(required_fields - item.keys())
        if missing:
            missing_fields.append(f"sample {index}: {', '.join(missing)}")
        file_name = item.get("file_name")
        if file_name and not (dataset_files / file_name).is_file():
            missing_files.append(str(dataset_files / file_name))

    if missing_fields:
        raise ValueError("GAIA samples are missing required fields: " + "; ".join(missing_fields[:5]))
    if missing_files:
        preview = ", ".join(missing_files[:5])
        raise FileNotFoundError(f"GAIA attachments not found ({len(missing_files)}): {preview}")
    return dataset


def canonicalize_answer(answer: str | None) -> str:
    if answer is None:
        return ""

    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\xa0": " ",
    }
    for old, new in replacements.items():
        answer = answer.replace(old, new)

    answer = answer.strip().strip("`").strip()
    answer = re.sub(r"^\*+|\*+$", "", answer).strip()
    return re.sub(r"^[\'\"]+|[\'\"]+$", "", answer).strip()


def extract_final_answer(raw_answer: str | list[str] | None) -> str:
    if isinstance(raw_answer, list):
        raw_answer = raw_answer[-1] if raw_answer else ""

    answer = raw_answer or ""
    if "FINAL ANSWER:" in answer:
        answer = answer.rsplit("FINAL ANSWER:", 1)[-1]

    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    return canonicalize_answer(lines[0] if lines else answer)


def parse_strategy(strategy_name: str) -> MergingStrategy:
    return MergingStrategy[strategy_name]


def build_result_rows(raw_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(raw_results, key=lambda item: item["index"])
    total_solved = 0
    rows = []
    for executed, item in enumerate(ordered, start=1):
        total_solved += int(item["Solved"])
        rows.append(
            {
                "Question": item["Question"],
                "GT": item["GT"],
                "Attempt answer": item["Attempt answer"],
                "Solved": item["Solved"],
                "Total solved": total_solved,
                "Total executed": executed,
                "Accuracy": total_solved / executed,
                "Time": item["Time"],
                "Total Cost": item["Total Cost"],
            }
        )
    return rows


def write_results(result_file: Path, raw_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = build_result_rows(raw_results)
    result_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = result_file.with_suffix(result_file.suffix + ".tmp")
    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary_file.replace(result_file)
    return rows


async def run_single_sample(
    index: int,
    item: dict[str, Any],
    args: argparse.Namespace,
    log_file_path: Path,
) -> dict[str, Any]:
    start_time = time.monotonic()
    task = item["Question"]
    file_name = item["file_name"]
    files = [str(args.dataset_files / file_name)] if file_name else []
    ground_truth = item["Final answer"]
    inputs = {"task": task, "files": files, "GT": ground_truth}

    swarmlog(
        "GPTSWARM",
        f"Starting sample {index}",
        Cost.instance().value,
        PromptTokens.instance().value,
        CompletionTokens.instance().value,
        log_file_path,
    )

    if args.method == "single":
        # Use a separate graph instance for each concurrently evaluated sample.
        runner = ToolTOT(domain="gaia", model_name=args.llm)
        raw_answer = await runner.run(inputs=inputs)
    else:
        runner = Swarm(
            ["ToolTOT"] * args.swarm_size,
            "gaia",
            model_name=args.llm,
            final_node_class="FinalDecision",
            final_node_kwargs={"strategy": parse_strategy(args.strategy)},
        )
        raw_answer = await runner.arun(inputs)

    answer = extract_final_answer(raw_answer)
    return {
        "index": index,
        "Question": task,
        "GT": ground_truth,
        "Attempt answer": answer,
        "Solved": question_scorer(answer, ground_truth),
        "Time": time.monotonic() - start_time,
        "Total Cost": Cost.instance().value,
    }


async def run_experiment(args: argparse.Namespace) -> Path:
    dataset = load_dataset(args.dataset_json, args.dataset_files)
    current_time = Time.instance().value or time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    Time.instance().value = current_time
    log_file_path = initialize_log_file("GAIA", current_time)

    safe_model_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.llm)
    result_file = args.result_file or (
        GPTSWARM_ROOT / "result" / "eval" / f"ToolTOT_{safe_model_name}_{current_time}.json"
    )
    write_results(result_file, [])

    print(
        f"GAIA run: samples={len(dataset)}, model={args.llm}, method={args.method}, "
        f"concurrency={args.concurrency}"
    )
    if args.method == "swarm":
        print(f"Swarm configuration: size={args.swarm_size}, strategy={args.strategy}")
    print(f"Results: {result_file}")

    semaphore = asyncio.Semaphore(args.concurrency)

    async def run_with_semaphore(index: int, item: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            return await run_single_sample(index, item, args, log_file_path)

    tasks = [
        asyncio.create_task(run_with_semaphore(index, item))
        for index, item in enumerate(dataset)
    ]
    raw_results: list[dict[str, Any]] = []

    for finished in asyncio.as_completed(tasks):
        result = await finished
        raw_results.append(result)
        rows = write_results(result_file, raw_results)

        print(f"Sample {result['index']}: {result['Attempt answer']}")
        swarmlog(
            "GPTSWARM",
            f"Finished {len(rows)}/{len(tasks)} samples",
            Cost.instance().value,
            PromptTokens.instance().value,
            CompletionTokens.instance().value,
            log_file_path,
        )

    solved = sum(int(row["Solved"]) for row in raw_results)
    accuracy = solved / len(raw_results) if raw_results else 0.0
    print(f"Completed: {solved}/{len(raw_results)} correct ({accuracy:.2%})")
    return result_file


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args = validate_args(apply_config(args))
        validate_runtime_environment(args)
    except (argparse.ArgumentTypeError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    asyncio.run(run_experiment(args))


if __name__ == "__main__":
    main()
