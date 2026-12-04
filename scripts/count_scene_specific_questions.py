#!/usr/bin/env python3
"""Count scene-specific planning question overlap across train and validation."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/manifests/planning_train.jsonl"),
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=Path("data/manifests/planning_validation.jsonl"),
    )
    return parser.parse_args()


def category(question: str) -> str:
    text = question.lower()
    if "need to brake" in text:
        return "brake"
    if "based on the traffic light" in text:
        return "traffic_light"
    if "based on the stop sign" in text:
        return "stop_sign"
    if "change lanes or deviate" in text:
        return "lane_or_center"
    return "other_planning"


def normalize(question: str) -> str:
    return re.sub(r"\s+", " ", question).strip()


def read_scene_specific(path: Path) -> list[str]:
    questions = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if category(row["question"]) == "other_planning":
                questions.append(normalize(row["question"]))
    return questions


def main() -> None:
    args = parse_args()
    train = read_scene_specific(args.train)
    validation = read_scene_specific(args.validation)

    train_unique = set(train)
    validation_unique = set(validation)
    overlap = train_unique & validation_unique

    print(f"Training scene-specific records: {len(train)}")
    print(f"Validation scene-specific records: {len(validation)}")
    print(f"Unique training questions: {len(train_unique)}")
    print(f"Unique validation questions: {len(validation_unique)}")
    print(f"Unique combined questions: {len(train_unique | validation_unique)}")
    print(f"Exact question overlap: {len(overlap)}")
    print(f"Train-only questions: {len(train_unique - validation_unique)}")
    print(f"Validation-only questions: {len(validation_unique - train_unique)}")


if __name__ == "__main__":
    main()
