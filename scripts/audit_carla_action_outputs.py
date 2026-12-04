"""Audit contradictions and negation in saved DriveLM-CARLA outputs offline."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import random
import re


EGO = r"(?:the ego (?:vehicle|car)|ego (?:vehicle|car))"
ACTION = r"(?P<action>remain stopped|stay stationary|stop|brake|slow down|decelerate|adjust its speed)"
NEGATIVE = re.compile(
    rf"\b{EGO} (?:should not|must not|does not need to|doesn't need to|need not) {ACTION}\b"
)
POSITIVE = re.compile(
    rf"\b{EGO} (?:should|must|needs to|has to) {ACTION}\b"
)
NO_BRAKING = re.compile(
    rf"\bno (?:reason|need)(?: for {EGO})? to (?:brake|slow down)\b"
)
CONDITION_PREFIX = re.compile(r"^\s*(?:if|unless|in case)\b")
CONDITION_SUFFIX = re.compile(r"^\s+(?:only\s+)?(?:if|unless|in case)\b")
CANONICAL_TEXT = {
    "UNKNOWN": "",
    "CONTINUE": "The ego vehicle can maintain its speed.",
    "BRAKE": "The ego vehicle should brake.",
    "STOP": "The ego vehicle should stop.",
    "TURN_OR_LANE_CHANGE": "The ego vehicle should change lanes.",
}


def action_family(match):
    return "STOP" if match["action"] in {"remain stopped", "stay stationary", "stop"} else "BRAKE"


def immediate_actions(text, pattern):
    immediate = set()
    conditional = set()
    for sentence in re.split(r"[.!?;]\s+|\n", text):
        for match in pattern.finditer(sentence):
            bucket = (
                conditional
                if CONDITION_PREFIX.match(sentence)
                or CONDITION_SUFFIX.match(sentence[match.end():])
                else immediate
            )
            bucket.add(action_family(match))
    return immediate, conditional


def audit_prediction(question, answer, evaluator):
    text = re.sub(r"[^\S\n]+", " ", answer.lower().replace("’", "'"))
    positive, conditional_positive = immediate_actions(text, POSITIVE)
    negative, conditional_negative = immediate_actions(text, NEGATIVE)
    original = evaluator.normalize_action(question, answer)
    if positive & negative or (positive and NO_BRAKING.search(text)):
        return "UNKNOWN", "contradictory ego instructions"
    if negative:
        # Evaluate remaining clauses after masking explicit negations.
        remaining = evaluator.normalize_action(question, NEGATIVE.sub(" ", text))
        if "STOP" in positive:
            return "STOP", "explicit negation reviewed"
        if "BRAKE" in positive:
            return "BRAKE", "explicit negation reviewed"
        return ("CONTINUE" if remaining in negative | {"UNKNOWN"} else remaining,
                "explicit negation reviewed")
    if (conditional_positive or conditional_negative) and not positive:
        label = "CONTINUE" if NO_BRAKING.search(text) else "UNKNOWN"
        return label, "conditional advice without an immediate action instruction"
    return original, None


def index(rows):
    indexed = {(row["frame_json"], row["node_id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate frame and node IDs")
    return indexed


def score_variant(rows, evaluator):
    revised = []
    flags = Counter()
    examples = {}
    for row in rows:
        category = evaluator.category(row["question"])
        if category not in evaluator.ACTION_CATEGORIES:
            revised.append(row)
            continue
        label, flag = audit_prediction(row["question"], row["prediction"], evaluator)
        revised.append(dict(row, prediction=CANONICAL_TEXT[label]) if flag else row)
        if flag:
            flags[category, flag] += 1
        examples.setdefault(category, []).append({
            **{field: row[field] for field in ("frame_json", "question", "reference", "prediction")},
            "original_label": evaluator.normalize_action(row["question"], row["prediction"]),
            "audited_label": label,
            "flag": flag,
        })
    rng = random.Random(42)
    return {
        "original": evaluator.score(rows),
        "audited": evaluator.score(revised),
        "flags": {f"{category} / {flag}": count for (category, flag), count in sorted(flags.items())},
        "review_sample": {
            category: rng.sample(group, min(2, len(group))) for category, group in examples.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "carla_action_metrics", args.project / "scripts/evaluate_action_metrics.py"
    )
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    reports = args.project / "reports"
    baseline = evaluator.load(reports / "planning_predicted_context_1000_full.jsonl")
    gated = evaluator.load(reports / "planning_predicted_context_gated_full.jsonl")
    baseline_index, gated_index = index(baseline), index(gated)
    if baseline_index.keys() != gated_index.keys() or any(
        (row["question"], row["reference"]) != (gated_index[key]["question"], gated_index[key]["reference"])
        for key, row in baseline_index.items()
    ):
        raise ValueError("Planning predictions and references do not align")

    cases = json.loads((reports / "case_studies/cases.json").read_text())
    case_results = []
    for case in cases:
        key = case["frame_json"], case["node_id"]
        if case["predicted_parent_prediction"] != baseline_index[key]["prediction"]:
            raise ValueError(f"Saved case and baseline prediction differ for {key}")
        conditions = {
            "image_only": case["image_only_prediction"],
            "predicted_parent": case["predicted_parent_prediction"],
            "gold_parent": case["gold_parent_prediction"],
            "gated": gated_index[key]["prediction"],
        }
        reassessed = {}
        for name, answer in conditions.items():
            audited_label, flag = audit_prediction(case["question"], answer, evaluator)
            reassessed[name] = {
                "prediction": answer,
                "original_label": evaluator.normalize_action(case["question"], answer),
                "audited_label": audited_label,
                "flag": flag,
            }
        case_results.append({**case, "reassessed": reassessed})

    summary = {
        "scope": "Sensitivity analysis for explicit ego negation, conditional advice, and contradictory instructions. "
                 "Reference labels and unflagged predictions use the original evaluator.",
        "all_predicted_parents": score_variant(baseline, evaluator),
        "threshold_gating": score_variant(gated, evaluator),
        "cases": case_results,
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
