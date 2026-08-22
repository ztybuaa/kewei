"""GAIA Runner using AgentSquare framework.

This script runs GAIA benchmark using the modular AgentSquare architecture.
Supports different combinations of Planning, Reasoning, ToolUse, and Memory modules.
"""

import argparse
import json
import os
import socket
import sys
import threading
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

# ============== 代理配置 ==============
# 只有显式配置 GAIA_PROXY_URL 时才覆盖当前进程的 HTTP(S) 代理。
PROXY_URL = os.environ.get("GAIA_PROXY_URL", "").strip()

def _check_proxy(proxy_url: str, timeout: float = 3.0) -> bool:
    """快速检测代理是否可用"""
    if not proxy_url:
        return False
    try:
        parsed = urllib.parse.urlparse(proxy_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 7890
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            result = sock.connect_ex((host, port))
        return result == 0
    except Exception:
        return False

if PROXY_URL:
    if not _check_proxy(PROXY_URL):
        raise RuntimeError(f"Configured GAIA proxy is unavailable: {PROXY_URL}")
    os.environ["HTTP_PROXY"] = PROXY_URL
    os.environ["HTTPS_PROXY"] = PROXY_URL
    os.environ["http_proxy"] = PROXY_URL
    os.environ["https_proxy"] = PROXY_URL
    print(f"[Proxy] 已启用代理: {PROXY_URL}")
# =====================================

# Use AgentSquare-compatible modules
from gaia_module_map import ModuleMap
from gaia_agent import GAIAAgent
from workflow import workflow_with_answer as workflow
from gaia_env import GAIAEnv
from gaia_tools import GAIAToolKit
from gaia_multimodal import GAIADataProcessor


def normalize_answer(text: str) -> str:
    """Normalize answer for comparison (case/whitespace only).

    More semantic/lexical normalization is handled separately in
    ``_normalize_lexical`` so that numeric logic stays predictable.
    """
    if text is None:
        return ""
    text = str(text).strip().lower()
    return " ".join(text.split())


def is_correct(pred: str, gt: str) -> bool:
    """Apply the report's normalized exact-match metric."""
    return normalize_answer(pred) == normalize_answer(gt)


def build_question(example: dict) -> str:
    """Build question string from example."""
    q = example.get("Question") or example.get("question") or ""
    level = example.get("Level") or example.get("task")
    file_name = example.get("file_name") or ""
    parts = [q]
    if level is not None:
        parts.append(f"[Level: {level}]")
    if file_name:
        parts.append(f"[Attached file: {file_name}]")
    return "\n".join(parts)


def load_gaia_examples(split: str, subset: str) -> List[dict]:
    """Load GAIA examples from parquet file."""
    base_dir = Path(os.path.dirname(__file__))
    parquet_path = base_dir / "data" / "gaia" / split / "metadata.parquet"

    if not parquet_path.exists():
        raise RuntimeError(f"GAIA parquet not found at '{parquet_path}'")

    print(f"Loading GAIA from: '{parquet_path}' (split='{split}', subset='{subset}')")
    df = pd.read_parquet(parquet_path)

    # Filter by level
    if subset:
        parts = subset.split("_")
        if len(parts) >= 2 and parts[1].startswith("level"):
            level_str = parts[1].replace("level", "")
            if "Level" in df.columns:
                df = df[df["Level"].astype(str) == str(level_str)]
                print(f"Filtered to Level={level_str}, num_samples={len(df)}")

    records = df.to_dict(orient="records")
    print(f"Loaded {len(records)} examples.")
    return records


def parse_indices(s: str) -> List[int]:
    """Parse comma-separated or range indices."""
    s = (s or "").strip()
    if not s:
        return []

    out = []
    for part in s.split(","):
        p = part.strip()
        if "-" in p:
            bounds = p.split("-")
            if len(bounds) != 2 or not all(bound.isdigit() for bound in bounds):
                raise ValueError(f"Invalid dataset index range: '{p}'")
            start, end = map(int, bounds)
            if start > end:
                raise ValueError(f"Dataset index range must be ascending: '{p}'")
            out.extend(range(start, end + 1))
        elif p.isdigit():
            out.append(int(p))
        elif p:
            raise ValueError(f"Invalid dataset index: '{p}'")

    # Deduplicate
    seen = set()
    dedup = []
    for x in out:
        if x not in seen:
            seen.add(x)
            dedup.append(x)
    return dedup


def normalize_cli_args(argv: List[str]) -> List[str]:
    r"""兼容测试方案中写在同一行的 ``\ --option`` 参数。

    Shell 会把反斜杠后的空格保留在参数开头，例如把 ``\ --model``
    解析为 ``" --model"``。这里只在参数去除左侧空白后以 ``--`` 开头时
    修正它，普通参数值保持原样。
    """
    normalized = []
    for argument in argv:
        stripped = argument.lstrip()
        normalized.append(stripped if stripped.startswith("--") else argument)
    return normalized


def _build_trace(env) -> str:
    """Build FULL trace from trajectory (no truncation for debugging)."""
    trace_lines = []
    for step_i, step in enumerate(env.trajectory):
        raw_action = step.get("raw_action", "")
        parsed_action = step.get("parsed_action", {})
        obs = step.get("observation", "")
        tool_resp = step.get("tool_response", "")
        done = step.get("done", False)

        trace_lines.append(f"{'='*60}")
        trace_lines.append(f"=== Step {step_i} ===")
        trace_lines.append(f"{'='*60}")
        trace_lines.append(f"\n[Raw Action / Reasoning Output]")
        trace_lines.append(raw_action)

        trace_lines.append(f"\n[Parsed Action]")
        trace_lines.append(f"  Type: {parsed_action.get('type', 'N/A')}")
        if parsed_action.get('type') == 'tool':
            trace_lines.append(f"  Tool: {parsed_action.get('tool_name', 'N/A')}")
            trace_lines.append(f"  Input: {parsed_action.get('tool_input', 'N/A')}")
        elif parsed_action.get('type') == 'final':
            trace_lines.append(f"  Content: {parsed_action.get('content', 'N/A')}")

        trace_lines.append(f"\n[Observation / Tool Result]")
        trace_lines.append(obs)

        if tool_resp:
            trace_lines.append(f"\n[Tool Use Module Response]")
            trace_lines.append(str(tool_resp))

        trace_lines.append(f"\n[Done: {done}]")
        trace_lines.append("")
    return "\n".join(trace_lines)


def _solve_one_question(
    run_i: int,
    ds_i: int,
    ex: dict,
    model: str,
    planning: str,
    reasoning: str,
    tooluse: str,
    memory: str,
    max_steps: int,
    processor: "GAIADataProcessor",
    memory_run_id: str,
) -> dict:
    """Solve a single GAIA question. Thread-safe: creates own agent/toolkit/env."""
    tid = threading.current_thread().name
    question = build_question(ex)
    gt = ex.get("Final answer") or ex.get("true_answer") or ""

    print(f"\n{'='*60}")
    print(f"[{tid}] [Sample {run_i}] Dataset index: {ds_i}")

    # Each thread gets its own modules, agent, toolkit, and env.
    # Invalid configurations fail loudly rather than changing the experiment.
    planning_module, reasoning_module, tooluse_module, memory_module = ModuleMap(
        planning=planning, reasoning=reasoning,
        tooluse=tooluse, memory=memory,
    )

    agent = GAIAAgent(
        name="GAIASolver",
        profile="You are an expert at solving GAIA benchmark questions.",
        MEMORY=memory_module,
        REASONING=reasoning_module,
        TOOLUSE=tooluse_module,
        PLANNING=planning_module,
        llms_type=[model],
        agent_id=memory_run_id,
    )
    toolkit = GAIAToolKit()

    attachments = processor.extract_attachments(ex)
    attachments_context = processor.format_context(attachments)

    env = GAIAEnv(
        question=question,
        attachments_context=attachments_context,
        ground_truth=gt,
        toolkit=toolkit,
        max_steps=max_steps,
    )

    try:
        reward, pred = workflow(agent, env)
    except Exception as e:
        import traceback
        print(f"[{tid}] [Error] Workflow failed for sample {run_i} (ds_index={ds_i}): {e}")
        print(f"[{tid}] [Error Traceback] {traceback.format_exc()}")
        pred = "UNKNOWN"
        reward = 0.0

    ok = is_correct(pred, gt)
    print(f"\n[{tid}] [Result] Sample {run_i} | Correct={ok} | Pred='{pred}' | GT='{gt}'")

    return {
        "index": run_i,
        "dataset_index": ds_i,
        "question": question,
        "prediction": pred,
        "ground_truth": gt,
        "correct": ok,
        "trace": _build_trace(env),
        "num_steps": len(env.trajectory),
        "full_trajectory": env.trajectory,
        "sub_tasks": getattr(env, 'sub_tasks', None),
        "planning_module": planning,
        "reasoning_module": reasoning,
    }


def run_gaia_agentsquare(
    model: str = "deepseek-chat",
    split: str = "validation",
    subset: str = "2023_level2",
    planning: str = "gaia",
    reasoning: str = "cotsc",
    tooluse: str = "former",
    memory: str = "generative",
    max_samples: Optional[int] = None,
    max_steps: int = 25,
    dataset_indices: Optional[List[int]] = None,
    concurrency: int = 1,
):
    """Run GAIA benchmark using AgentSquare framework.

    Args:
        model: LLM model name (default: deepseek-chat)
        split: Dataset split (validation/test)
        subset: Subset like 2023_level1, 2023_level2, 2023_level3
        planning: Planning module (none/io/deps/gaia)
        reasoning: Reasoning module (none/io/cot/cotsc/tot/react/selfrefine/dilu)
        tooluse: ToolUse module (none/io/former/anytool)
        memory: Memory module (none/dilu/voyage/tp/generative)
        max_samples: Maximum number of samples to run
        max_steps: Maximum steps per question
        dataset_indices: Specific indices to run
        concurrency: Number of questions to process in parallel (default 1 = sequential)
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if max_samples is not None and max_samples < 0:
        raise ValueError("max_samples cannot be negative")
    if memory.lower() != "none" and concurrency != 1:
        raise ValueError(
            "Persistent GAIA memory requires --concurrency 1 so experience ordering and writes are deterministic"
        )

    ds = load_gaia_examples(split=split, subset=subset)

    print(f"\n[AgentSquare] Config:")
    print(f"  Planning: {planning}  |  Reasoning: {reasoning}")
    print(f"  ToolUse: {tooluse}  |  Memory: {memory}")
    print(f"  Model: {model}  |  Concurrency: {concurrency}")

    processor = GAIADataProcessor(base_dir=str(Path(__file__).resolve().parent))
    memory_run_id = f"run_{uuid.uuid4().hex[:12]}"

    selected_indices = list(range(len(ds)))
    if dataset_indices:
        invalid_indices = [i for i in dataset_indices if not 0 <= i < len(ds)]
        if invalid_indices:
            raise IndexError(
                f"Dataset indices out of range for {subset} ({len(ds)} examples): {invalid_indices}"
            )
        selected_indices = dataset_indices
    if max_samples is not None:
        selected_indices = selected_indices[:max_samples]

    results = []

    if concurrency <= 1:
        # Sequential mode (original behavior)
        total = 0
        correct = 0
        for run_i, ds_i in enumerate(selected_indices):
            res = _solve_one_question(
                run_i, ds_i, ds[ds_i], model, planning, reasoning,
                tooluse, memory, max_steps, processor, memory_run_id,
            )
            total += 1
            correct += int(res["correct"])
            res["running_accuracy"] = correct / total
            results.append(res)
            print(f"[Running] Accuracy={correct/total:.3f} ({correct}/{total})")
    else:
        # Concurrent mode
        print(f"\n[Concurrency] Processing {len(selected_indices)} questions with {concurrency} workers")
        futures = {}
        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="gaia") as pool:
            for run_i, ds_i in enumerate(selected_indices):
                fut = pool.submit(
                    _solve_one_question,
                    run_i, ds_i, ds[ds_i], model, planning, reasoning,
                    tooluse, memory, max_steps, processor, memory_run_id,
                )
                futures[fut] = run_i

            for fut in as_completed(futures):
                try:
                    res = fut.result()
                    results.append(res)
                    done_count = len(results)
                    correct_so_far = sum(1 for r in results if r["correct"])
                    print(f"[Progress] {done_count}/{len(selected_indices)} done | "
                          f"Accuracy so far: {correct_so_far/done_count:.3f}")
                except Exception as e:
                    import traceback
                    print(f"[Error] Question failed: {e}\n{traceback.format_exc()}")

        # Sort by original index for consistent output
        results.sort(key=lambda r: r["index"])
        # Recompute running accuracy in order
        running_correct = 0
        for r in results:
            running_correct += int(r["correct"])
            r["running_accuracy"] = running_correct / (r["index"] + 1)

    total = len(results)
    correct = sum(1 for r in results if r["correct"])

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)

    config_str = f"P{planning}_R{reasoning}_T{tooluse}_M{memory}"
    out_path = out_dir / f"gaia_agentsquare_{model.replace('/', '_')}_{subset}_{config_str}_{timestamp}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "model": model,
                "split": split,
                "subset": subset,
                "planning": planning,
                "reasoning": reasoning,
                "tooluse": tooluse,
                "memory": memory,
                "memory_run_id": memory_run_id,
                "max_steps": max_steps,
                "concurrency": concurrency,
            },
            "total": total,
            "correct": correct,
            "accuracy": correct / total if total else 0.0,
            "results": results,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"[Final] Total={total}, Correct={correct}, Accuracy={correct/total if total else 0:.3f}")
    print(f"[Saved] {out_path}")

    return correct / total if total else 0.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run GAIA with AgentSquare framework")

    parser.add_argument("--model", type=str, default="deepseek-chat",
                        help="LLM model name")
    parser.add_argument("--split", type=str, choices=["validation", "test"], default="validation",
                        help="Dataset split")
    parser.add_argument("--subset", type=str,
                        choices=["2023_level1", "2023_level2", "2023_level3", "2023_all"],
                        default="2023_level2",
                        help="Subset (e.g., 2023_level1, 2023_level2, 2023_level3)")

    # Module selection
    parser.add_argument("--planning", type=str, choices=["none", "io", "deps", "gaia"], default="gaia",
                        help="Planning module: none/io/deps/gaia")
    parser.add_argument("--reasoning", type=str,
                        choices=["io", "cot", "cotsc", "tot", "react", "selfrefine", "dilu"],
                        default="cotsc",
                        help="Reasoning module: io/cot/cotsc/tot/react/selfrefine/dilu")
    parser.add_argument("--tooluse", type=str, choices=["none", "io", "former", "anytool"], default="former",
                        help="ToolUse module: none/io/former/anytool")
    parser.add_argument("--memory", type=str,
                        choices=["none", "dilu", "voyage", "voyager", "tp", "generative", "session"],
                        default="generative",
                        help="Memory module: none/dilu/voyage/voyager/tp/generative/session")

    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum samples to run")
    parser.add_argument("--max_steps", type=int, default=25,
                        help="Maximum steps per question")
    parser.add_argument("--dataset_indices", type=str, default="",
                        help="Specific indices to run (e.g., '0-9' or '1,3,5')")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Number of questions to solve in parallel (default 1 = sequential)")

    raw_cli_args = sys.argv[1:]
    normalized_cli_args = normalize_cli_args(raw_cli_args)
    if normalized_cli_args != raw_cli_args:
        print("[CLI] 已兼容测试方案中的 `\\ --参数` 单行格式。", file=sys.stderr)
    args = parser.parse_args(normalized_cli_args)

    # Clear session memory at start of each run
    from gaia_memory_modules import MemorySession
    MemorySession.clear_session()
    print("[Info] Session memory cleared for fresh start")

    run_gaia_agentsquare(
        model=args.model,
        split=args.split,
        subset=args.subset,
        planning=args.planning,
        reasoning=args.reasoning,
        tooluse=args.tooluse,
        memory=args.memory,
        max_samples=args.max_samples,
        max_steps=args.max_steps,
        dataset_indices=parse_indices(args.dataset_indices),
        concurrency=args.concurrency,
    )
