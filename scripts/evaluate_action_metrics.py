#!/usr/bin/env python3
"""Evaluate semantic action agreement for three planning prediction files.

The mapping is question-aware because "no reason to brake" means CONTINUE for
a brake question, while "cannot change lanes" means CONTINUE for a lane question.
UNKNOWN predictions count as incorrect and are reported separately.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ACTIONS = (
    "STOP",
    "BRAKE",
    "CONTINUE",
    "TURN_OR_LANE_CHANGE",
)
ALL_LABELS = ACTIONS + ("UNKNOWN",)
ACTION_CATEGORIES = ("brake", "lane_or_center", "stop_sign", "traffic_light")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-only", type=Path, required=True)
    parser.add_argument("--predicted-parent", type=Path, required=True)
    parser.add_argument("--gold-parent", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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


def normalize_action(question: str, answer: str) -> str:
    q_category = category(question)
    text = re.sub(r"[^a-z0-9 ]+", " ", answer.lower())
    text = re.sub(r"\s+", " ", text).strip()

    # Negative lane-change statements describe staying in the current lane.
    cannot_change = any(
        phrase in text
        for phrase in (
            "cannot change lane",
            "can not change lane",
            "not change lane",
            "does not change lane",
            "no need to change lane",
            "does not need to change lane",
            "stay on its current lane",
            "stay in the current lane",
            "stay near the lane center",
        )
    )

    # Explicit stop decisions take priority over generic brake/slow wording.
    stop = any(
        phrase in text
        for phrase in (
            "slow down and stop",
            "stop at the stop sign",
            "stop at the traffic light",
            "remain stopped",
            "keep stationary",
            "stay stationary",
            "should stop",
            "must stop",
        )
    )

    # "No reason/need to brake" and no-effect traffic controls mean continue.
    continue_action = any(
        phrase in text
        for phrase in (
            "no reason for the ego vehicle to brake",
            "no need for the ego vehicle to brake",
            "does not need to brake",
            "there is no reason to brake",
            "can maintain its speed",
            "maintain its speed and continue",
            "continue driving",
            "keep going at the same speed",
            "stay on its current lane",
            "stay in the current lane",
            "no traffic light affecting",
            "no stop sign affecting",
            "not affected by a traffic light",
            "not affected by a stop sign",
            "stop sign has already been cleared",
            "stop sign which has already been cleared",
            "already cleared",
        )
    )

    brake = any(
        phrase in text
        for phrase in (
            "should brake",
            "need to brake",
            "brake because",
            "slow down",
            "decelerate",
            "adjust its speed",
        )
    )

    turn_or_change = any(
        phrase in text
        for phrase in (
            "change lane",
            "change lanes",
            "change to the opposite lane",
            "change to another lane",
            "change back to the original lane",
            "changed to another lane",
            "changing to another lane",
            "deviate from the lane",
            "turn left",
            "turn right",
            "turning",
            "make a turn",
        )
    )

    if stop:
        return "STOP"
    if q_category == "lane_or_center" and cannot_change:
        return "CONTINUE"
    if continue_action:
        return "CONTINUE"
    if q_category == "lane_or_center" and turn_or_change:
        return "TURN_OR_LANE_CHANGE"
    if turn_or_change:
        return "TURN_OR_LANE_CHANGE"
    if brake:
        return "BRAKE"

    # For a lane question, a direct statement that no deviation is needed is
    # semantically equivalent to continuing in the current lane.
    if q_category == "lane_or_center" and any(
        phrase in text
        for phrase in ("no deviation", "no obstruction", "can stay", "stay centered")
    ):
        return "CONTINUE"

    return "UNKNOWN"


def validate_alignment(named_rows: dict[str, list[dict]]) -> None:
    lengths = {name: len(rows) for name, rows in named_rows.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Prediction files have different lengths: {lengths}")

    names = list(named_rows)
    for position in range(lengths[names[0]]):
        keys = {
            name: (
                rows[position].get("index"),
                rows[position].get("frame_json"),
                rows[position].get("node_id"),
            )
            for name, rows in named_rows.items()
        }
        if len(set(keys.values())) != 1:
            raise ValueError(f"Rows are not aligned at position {position}: {keys}")


def score(rows: list[dict]) -> dict:
    correct = 0
    unknown = 0
    reference_counts = Counter()
    prediction_counts = Counter()
    confusion = Counter()
    by_category: dict[str, list[dict]] = defaultdict(list)

    evaluated_rows = [
        row for row in rows if category(row["question"]) in ACTION_CATEGORIES
    ]

    for row in evaluated_rows:
        ref = normalize_action(row["question"], row["reference"])
        pred = normalize_action(row["question"], row["prediction"])
        label = category(row["question"])
        reference_counts[ref] += 1
        prediction_counts[pred] += 1
        confusion[(ref, pred)] += 1
        if pred == "UNKNOWN":
            unknown += 1
        if ref != "UNKNOWN" and ref == pred:
            correct += 1
        by_category[label].append({"reference": ref, "prediction": pred})

    total = len(evaluated_rows)
    mapped = total - unknown
    per_category = {}
    for label, category_rows in sorted(by_category.items()):
        category_correct = sum(
            row["reference"] == row["prediction"] for row in category_rows
        )
        category_unknown = sum(row["prediction"] == "UNKNOWN" for row in category_rows)
        per_category[label] = {
            "n": len(category_rows),
            "accuracy": category_correct / len(category_rows),
            "mapped_prediction_coverage": (
                (len(category_rows) - category_unknown) / len(category_rows)
            ),
        }

    # Macro-F1 over the four intended action labels. UNKNOWN is treated as a
    # prediction failure rather than a reference class.
    per_action = {}
    f1_values = []
    for action in ACTIONS:
        tp = confusion[(action, action)]
        fp = sum(confusion[(ref, action)] for ref in ALL_LABELS if ref != action)
        fn = sum(confusion[(action, pred)] for pred in ALL_LABELS if pred != action)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_action[action] = {
            "support": sum(confusion[(action, pred)] for pred in ALL_LABELS),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1_values.append(f1)

    return {
        "n": total,
        "excluded_non_action_rows": len(rows) - len(evaluated_rows),
        "accuracy": correct / total if total else 0.0,
        "reference_action_coverage": (
            (total - reference_counts["UNKNOWN"]) / total if total else 0.0
        ),
        "mapped_prediction_coverage": mapped / total if total else 0.0,
        "unknown_predictions": unknown,
        "macro_f1": sum(f1_values) / len(f1_values),
        "reference_counts": dict(reference_counts),
        "prediction_counts": dict(prediction_counts),
        "per_category": per_category,
        "per_action": per_action,
        "confusion": {
            f"{reference}->{prediction}": count
            for (reference, prediction), count in sorted(confusion.items())
        },
    }


def main() -> None:
    args = parse_args()
    named_rows = {
        "image_only": load(args.image_only),
        "predicted_parent": load(args.predicted_parent),
        "gold_parent": load(args.gold_parent),
    }
    validate_alignment(named_rows)

    report = {name: score(rows) for name, rows in named_rows.items()}
    for name, result in report.items():
        print(f"\n{name}")
        print(f"Action samples: {result['n']}")
        print(f"Excluded non-action rows: {result['excluded_non_action_rows']}")
        print(f"Action accuracy: {result['accuracy']:.3f}")
        print(f"Reference action coverage: {result['reference_action_coverage']:.3f}")
        print(f"Mapped prediction coverage: {result['mapped_prediction_coverage']:.3f}")
        print(f"Macro-F1: {result['macro_f1']:.3f}")
        print("By planning category:")
        for label, values in result["per_category"].items():
            print(
                f"  {label:16} n={values['n']:4} "
                f"accuracy={values['accuracy']:.3f} "
                f"coverage={values['mapped_prediction_coverage']:.3f}"
            )
        print("Per action:")
        for action, values in result["per_action"].items():
            print(
                f"  {action:20} support={values['support']:4} "
                f"precision={values['precision']:.3f} "
                f"recall={values['recall']:.3f} "
                f"F1={values['f1']:.3f}"
            )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved action report to {args.output}")


if __name__ == "__main__":
    main()
