#!/usr/bin/env python3
"""Summarize the average planning/context scenario by frame."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


TASKS = ("perception", "prediction", "planning", "behavior")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/planning_validation.jsonl"),
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(rows: list[dict]) -> dict:
    frames = defaultdict(list)
    for row in rows:
        frames[row["frame_json"]].append(row)

    target_parent_counts = []
    target_task_counts = {task: [] for task in TASKS}
    frame_parent_nodes = []
    frame_parent_tasks = {task: [] for task in TASKS}
    frame_linked_nodes = []

    for frame_json, frame_rows in frames.items():
        parent_nodes = set()
        linked_nodes = set()
        frame_task_counts = Counter()

        for row in frame_rows:
            parents = row.get("parent_context", [])
            linked = row.get("linked_context", parents)

            target_parent_counts.append(len(parents))
            counts = Counter(item.get("task") for item in parents)
            for task in TASKS:
                target_task_counts[task].append(counts.get(task, 0))

            for item in parents:
                parent_nodes.add(item.get("node_id"))
                frame_task_counts[item.get("task")] += 1
            for item in linked:
                linked_nodes.add(item.get("node_id"))

        frame_parent_nodes.append(len(parent_nodes))
        frame_linked_nodes.append(len(linked_nodes))
        for task in TASKS:
            frame_parent_tasks[task].append(frame_task_counts.get(task, 0))

    return {
        "frames": len(frames),
        "planning_records": len(rows),
        "planning_records_per_frame": len(rows) / len(frames),
        "per_target": {
            "parent_nodes_mean": mean(target_parent_counts),
            "parent_nodes_max": max(target_parent_counts, default=0),
            "parent_task_mean": {
                task: mean(target_task_counts[task]) for task in TASKS
            },
        },
        "per_frame_unique_parent_context": {
            "nodes_mean": mean(frame_parent_nodes),
            "nodes_max": max(frame_parent_nodes, default=0),
            "task_mean": {
                task: mean(frame_parent_tasks[task]) for task in TASKS
            },
        },
        "per_frame_unique_linked_context": {
            "nodes_mean": mean(frame_linked_nodes),
            "nodes_max": max(frame_linked_nodes, default=0),
        },
    }


def main() -> None:
    args = parse_args()
    result = summarize(load(args.manifest))

    print(f"Frames: {result['frames']}")
    print(f"Planning QA records: {result['planning_records']}")
    print(
        "Planning QA records per frame: "
        f"{result['planning_records_per_frame']:.2f}"
    )

    target = result["per_target"]
    print("\nPer planning target:")
    print(f"  Parent nodes mean: {target['parent_nodes_mean']:.2f}")
    print(f"  Parent nodes max:  {target['parent_nodes_max']}")
    for task, count in target["parent_task_mean"].items():
        print(f"  Parent {task:11}: {count:.2f}")

    frame = result["per_frame_unique_parent_context"]
    print("\nPer frame, unique parent context across all planning targets:")
    print(f"  Parent nodes mean: {frame['nodes_mean']:.2f}")
    print(f"  Parent nodes max:  {frame['nodes_max']}")
    for task, count in frame["task_mean"].items():
        print(f"  Parent {task:11}: {count:.2f}")

    linked = result["per_frame_unique_linked_context"]
    print("\nPer frame, unique linked context diagnostics:")
    print(f"  Linked nodes mean: {linked['nodes_mean']:.2f}")
    print(f"  Linked nodes max:  {linked['nodes_max']}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nSaved summary to {args.output}")


if __name__ == "__main__":
    main()
