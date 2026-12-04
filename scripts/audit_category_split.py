#!/usr/bin/env python3
"""Audit category counts and exact question repetition by route split."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


TASKS = ("perception", "prediction", "planning", "behavior")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    return parser.parse_args()


def route_group(path: Path) -> str | None:
    for part in path.parts:
        match = re.match(r"(Route\d+)_Rep\d+$", part)
        if match:
            return match.group(1)
    return None


def normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", question).strip()


def load_split(path: Path) -> dict[str, set[str]]:
    split = json.loads(path.read_text())
    return {
        "train": set(split["train_groups"]),
        "validation": set(split["validation_groups"]),
    }


def collect(qa_root: Path, split_groups: dict[str, set[str]]) -> dict:
    records = {
        split: {
            task: []
            for task in TASKS
        }
        for split in split_groups
    }
    frame_counts = Counter()

    for path in sorted(qa_root.rglob("*.json")):
        group = route_group(path)
        if group is None:
            continue
        split = next(
            (name for name, groups in split_groups.items() if group in groups),
            None,
        )
        if split is None:
            continue

        frame_counts[split] += 1
        data = json.loads(path.read_text())
        for task in TASKS:
            for item in data.get("QA", {}).get(task, []):
                question = normalize_question(item.get("Q", ""))
                records[split][task].append(question)

    return {"records": records, "frame_counts": frame_counts}


def summarize(questions: list[str]) -> dict:
    counts = Counter(questions)
    repeated_templates = {
        question: count for question, count in counts.items() if count > 1
    }
    return {
        "records": len(questions),
        "unique_exact_questions": len(counts),
        "repeated_occurrences": len(questions) - len(counts),
        "repeated_exact_templates": len(repeated_templates),
        "max_frequency": max(counts.values(), default=0),
    }


def main() -> None:
    args = parse_args()
    split_groups = load_split(args.split)
    result = collect(args.qa_root, split_groups)
    records = result["records"]

    print("Frames:")
    for split, count in result["frame_counts"].items():
        print(f"  {split:10} {count}")

    for task in TASKS:
        print(f"\n{task}")
        summaries = {}
        for split in ("train", "validation"):
            summaries[split] = summarize(records[split][task])
            summary = summaries[split]
            print(
                f"  {split:10} records={summary['records']:7} "
                f"unique={summary['unique_exact_questions']:7} "
                f"repeated_occurrences={summary['repeated_occurrences']:7} "
                f"repeated_templates={summary['repeated_exact_templates']:6} "
                f"max_frequency={summary['max_frequency']:4}"
            )

        train_questions = set(records["train"][task])
        validation_questions = set(records["validation"][task])
        overlap = train_questions & validation_questions
        print(f"  exact train/validation overlap: {len(overlap)}")

        if summaries["train"]["records"]:
            print(
                f"  train records/frame: "
                f"{summaries['train']['records'] / result['frame_counts']['train']:.2f}"
            )
        if summaries["validation"]["records"]:
            print(
                f"  validation records/frame: "
                f"{summaries['validation']['records'] / result['frame_counts']['validation']:.2f}"
            )


if __name__ == "__main__":
    main()
