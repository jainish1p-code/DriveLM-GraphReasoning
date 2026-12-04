#!/usr/bin/env python3
"""Build a predicted-parent planning variant using top-k confidence filtering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_training_variants import build_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planning-manifest", type=Path, required=True)
    parser.add_argument("--scored-parent-predictions", type=Path, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(row: dict) -> tuple[str, str]:
    return row["frame_json"], row["node_id"]


def main() -> None:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1")

    planning_rows = load_jsonl(args.planning_manifest)
    scored_rows = load_jsonl(args.scored_parent_predictions)
    scored = {key(row): row for row in scored_rows}

    output_rows = []
    missing = []
    total_before = 0
    total_after = 0
    for row in planning_rows:
        candidates = []
        for item in row.get("parent_context", []):
            parent = scored.get((row["frame_json"], item["node_id"]))
            if parent is None:
                missing.append((row["frame_json"], item["node_id"]))
                continue
            updated = dict(item)
            updated["answer"] = parent["prediction"]
            updated["mean_token_logprob"] = parent["mean_token_logprob"]
            candidates.append(updated)

        if len(candidates) != len(row.get("parent_context", [])):
            continue

        # Rank only for selection. Restore the original graph order before
        # serializing the prompt so filtering does not introduce an unrelated
        # prompt-order confound when len(candidates) <= top_k.
        ranked = sorted(
            candidates,
            key=lambda item: item["mean_token_logprob"],
            reverse=True,
        )
        selected_ids = {item["node_id"] for item in ranked[: args.top_k]}
        selected = [item for item in candidates if item["node_id"] in selected_ids]
        total_before += len(candidates)
        total_after += len(selected)

        output_rows.append(
            {
                "context_mode": f"predicted_parent_context_topk_{args.top_k}",
                "frame_json": row["frame_json"],
                "route_group": row["route_group"],
                "route_rep": row["route_rep"],
                "split": row["split"],
                "image_path": row["image_path"],
                "node_id": row["node_id"],
                "cluster": row["cluster"],
                "layer": row["layer"],
                "question": row["question"],
                "answer": row["answer"],
                "parent_context_ids": [item["node_id"] for item in selected],
                "selected_parent_confidences": [
                    item["mean_token_logprob"] for item in selected
                ],
                "input_text": build_prompt(
                    {**row, "parent_context": selected},
                    "gold_parent_context",
                ),
            }
        )

    if missing:
        unique_missing = sorted(set(missing))
        raise ValueError(f"Missing {len(unique_missing)} parent scores; first={unique_missing[0]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    mean_before = total_before / len(output_rows) if output_rows else 0.0
    mean_after = total_after / len(output_rows) if output_rows else 0.0
    print(f"Planning rows: {len(planning_rows)}")
    print(f"Top-k rows: {len(output_rows)}")
    print(f"Mean parent nodes before filtering: {mean_before:.2f}")
    print(f"Mean parent nodes after top-{args.top_k}: {mean_after:.2f}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
