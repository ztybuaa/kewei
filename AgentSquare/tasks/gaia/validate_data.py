"""Validate the local GAIA layout before starting a paid model run."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


EXPECTED_LEVEL_COUNTS = {
    "validation": {"1": 53, "2": 86, "3": 26},
    "test": {"1": 93, "2": 159, "3": 49},
}
REQUIRED_COLUMNS = {"task_id", "Question", "Level", "Final answer", "file_name"}


def validate_split(data_dir: Path, split: str) -> None:
    split_dir = data_dir / split
    metadata_path = split_dir / "metadata.parquet"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing GAIA metadata: {metadata_path}")

    frame = pd.read_parquet(metadata_path)
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{metadata_path} is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    actual_counts = frame["Level"].astype(str).value_counts().sort_index().to_dict()
    expected_counts = EXPECTED_LEVEL_COUNTS[split]
    if actual_counts != expected_counts:
        raise ValueError(
            f"Unexpected {split} level counts: {actual_counts}; expected {expected_counts}"
        )

    missing_attachments = []
    for file_name in frame["file_name"].fillna(""):
        file_name = str(file_name).strip()
        if file_name and not (split_dir / Path(file_name).name).is_file():
            missing_attachments.append(file_name)

    if missing_attachments:
        preview = ", ".join(missing_attachments[:5])
        raise FileNotFoundError(
            f"{split} is missing {len(missing_attachments)} attachment(s), including: {preview}"
        )

    attachment_count = int(frame["file_name"].fillna("").astype(str).str.strip().ne("").sum())
    print(
        f"[OK] {split}: {len(frame)} examples, levels={actual_counts}, "
        f"referenced_attachments={attachment_count}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "gaia",
        help="Directory containing validation/ and test/ (default: tasks/gaia/data/gaia)",
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test", "all"],
        default="validation",
        help="Split to validate",
    )
    args = parser.parse_args()

    splits = EXPECTED_LEVEL_COUNTS if args.split == "all" else [args.split]
    for split in splits:
        validate_split(args.data_dir.resolve(), split)


if __name__ == "__main__":
    main()
