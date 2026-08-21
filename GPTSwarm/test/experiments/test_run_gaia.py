import argparse
import json

import pytest

from experiments.run_gaia import (
    build_result_rows,
    extract_final_answer,
    load_dataset,
    validate_args,
    write_results,
)


pytestmark = pytest.mark.mock_llm


def test_extract_final_answer_normalizes_model_formatting():
    assert extract_final_answer(["Reasoning\nFINAL ANSWER: **\u201cParis\u201d**\nMore text"]) == "Paris"


def test_load_dataset_checks_referenced_attachments(tmp_path):
    dataset_path = tmp_path / "level.json"
    files_path = tmp_path / "files"
    files_path.mkdir()
    dataset_path.write_text(
        json.dumps([{"Question": "Q", "Final answer": "A", "file_name": "missing.pdf"}]),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="missing.pdf"):
        load_dataset(dataset_path, files_path)


def test_validate_args_rejects_zero_concurrency(tmp_path):
    dataset_path = tmp_path / "level.json"
    dataset_path.write_text("[]", encoding="utf-8")
    args = argparse.Namespace(
        dataset_json=dataset_path,
        dataset_files=tmp_path,
        result_file=None,
        concurrency=0,
        swarm_size=3,
        method="swarm",
        strategy="SelectBest",
    )

    with pytest.raises(argparse.ArgumentTypeError, match="at least 1"):
        validate_args(args)


def test_result_rows_are_ordered_and_recompute_running_accuracy():
    raw_results = [
        {
            "index": 1,
            "Question": "Q2",
            "GT": "A2",
            "Attempt answer": "wrong",
            "Solved": False,
            "Time": 2.0,
            "Total Cost": 0.2,
        },
        {
            "index": 0,
            "Question": "Q1",
            "GT": "A1",
            "Attempt answer": "A1",
            "Solved": True,
            "Time": 1.0,
            "Total Cost": 0.1,
        },
    ]

    rows = build_result_rows(raw_results)

    assert [row["Question"] for row in rows] == ["Q1", "Q2"]
    assert [row["Accuracy"] for row in rows] == [1.0, 0.5]


def test_write_results_creates_parent_and_valid_json(tmp_path):
    result_file = tmp_path / "nested" / "result.json"

    write_results(result_file, [])

    assert json.loads(result_file.read_text(encoding="utf-8")) == []
    assert not result_file.with_suffix(".json.tmp").exists()
