#!/usr/bin/env python3
"""Select and render successful and failed graph-context case studies."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from evaluate_action_metrics import normalize_action
from make_report_figures import draw_graph, load_nodes, resolve_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-only", type=Path, required=True)
    parser.add_argument("--predicted-parent", type=Path, required=True)
    parser.add_argument("--gold-parent", type=Path, required=True)
    parser.add_argument("--parent-predictions", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--category", default="brake")
    parser.add_argument("--num-cases", type=int, default=5)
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


def key(row: dict) -> tuple:
    return row["index"], row["frame_json"], row["node_id"]


def route_group(frame_json: str) -> str:
    for part in Path(frame_json).parts:
        if part.startswith("Route"):
            return part
    return frame_json


def resolve_parents(frame_data: dict, target_node_id: str) -> tuple[dict, list[dict]]:
    rows, by_cluster = load_nodes(frame_data)
    target = next(row for row in rows if row["node_id"] == target_node_id)
    parents = []
    for cluster, local_index in target["con_down"]:
        candidates = by_cluster.get(cluster, [])
        if 0 <= local_index < len(candidates):
            parents.append(candidates[local_index])
    return target, parents


def render_case(
    label: str,
    row: dict,
    image_root: Path,
    output_dir: Path,
    parent_predictions: dict[tuple[str, str], str],
) -> dict:
    frame_path = Path(row["frame_json"])
    frame_data = json.loads(frame_path.read_text())
    target, parents = resolve_parents(frame_data, row["node_id"])
    front_path = resolve_image(frame_data["image_paths"]["CAM_FRONT"], image_root)

    front_output = output_dir / f"{label}_front.jpg"
    gold_graph_output = output_dir / f"{label}_gold_graph.png"
    predicted_graph_output = output_dir / f"{label}_predicted_graph.png"
    shutil.copy2(front_path, front_output)

    predicted_parents = []
    for parent in parents:
        predicted_parent = dict(parent)
        prediction_key = (row["frame_json"], parent["node_id"])
        predicted_parent["answer"] = parent_predictions.get(
            prediction_key,
            "[missing parent prediction]",
        )
        predicted_parent["predicted_context"] = True
        predicted_parents.append(predicted_parent)

    draw_graph(
        target,
        parents,
        gold_graph_output,
        title="Gold parent context — reference answers",
    )
    draw_graph(
        target,
        predicted_parents,
        predicted_graph_output,
        title="Predicted parent context — model-generated answers",
    )

    return {
        "label": label,
        "frame_json": row["frame_json"],
        "node_id": row["node_id"],
        "category": category(row["question"]),
        "question": row["question"],
        "reference": row["reference"],
        "image_only_prediction": row["image_only_prediction"],
        "predicted_parent_prediction": row["predicted_parent_prediction"],
        "gold_parent_prediction": row["gold_parent_prediction"],
        "image_only_f1": row["image_only_f1"],
        "predicted_parent_f1": row["predicted_parent_f1"],
        "gold_parent_f1": row["gold_parent_f1"],
        "reference_action": row["reference_action"],
        "image_only_action": row["image_only_action"],
        "predicted_parent_action": row["predicted_parent_action"],
        "gold_parent_action": row["gold_parent_action"],
        "parent_count": len(parents),
        "front_image": str(front_output),
        "gold_graph_image": str(gold_graph_output),
        "predicted_graph_image": str(predicted_graph_output),
        "graph_image": str(
            predicted_graph_output
            if label.startswith("case_failure")
            else gold_graph_output
        ),
    }


def write_markdown(cases: list[dict], output: Path) -> None:
    lines = [
        "# Two CARLA Graph-Reasoning Case Studies",
        "",
        "The success case is selected by the largest gold-context improvement over image-only. ",
        "The failure case is selected by the largest gold-context improvement over predicted-parent context.",
        "",
    ]
    for case in cases:
        label = (
            "Successful graph assistance"
            if case["label"].startswith("case_success")
            else "Predicted-context error propagation"
        )
        lines.extend(
            [
                f"## {label}",
                "",
                f"- Frame: `{case['frame_json']}`",
                f"- Target node: `{case['node_id']}`",
                f"- Parent QA nodes: {case['parent_count']}",
                f"- Image-only F1: `{case['image_only_f1']:.3f}`",
                f"- Predicted-parent F1: `{case['predicted_parent_f1']:.3f}`",
                f"- Gold-parent F1: `{case['gold_parent_f1']:.3f}`",
                f"- Reference action: `{case['reference_action']}`",
                f"- Image-only action: `{case['image_only_action']}`",
                f"- Predicted-parent action: `{case['predicted_parent_action']}`",
                f"- Gold-parent action: `{case['gold_parent_action']}`",
                "",
                f"**Question:** {case['question']}",
                "",
                f"**Reference:** {case['reference']}",
                "",
                "### Front-camera frame",
                "",
                f"![Front-camera frame](figures/{Path(case['front_image']).name})",
                "",
                "### QA graph",
                "",
                f"**Gold parent answers:**  ",
                "",
                f"![Gold QA graph](figures/{Path(case['gold_graph_image']).name})",
                "",
                f"**Predicted parent answers:**  ",
                "",
                f"![Predicted QA graph](figures/{Path(case['predicted_graph_image']).name})",
                "",
                "### Model outputs",
                "",
                f"**Image only:** {case['image_only_prediction']}",
                "",
                f"**Predicted parent context:** {case['predicted_parent_prediction']}",
                "",
                f"**Gold parent context:** {case['gold_parent_prediction']}",
                "",
            ]
        )
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    image_rows = {key(row): row for row in load(args.image_only)}
    predicted_rows = {key(row): row for row in load(args.predicted_parent)}
    gold_rows = {key(row): row for row in load(args.gold_parent)}
    parent_predictions = {
        (row["frame_json"], row["node_id"]): row["prediction"]
        for row in load(args.parent_predictions)
    }

    common_keys = set(image_rows) & set(predicted_rows) & set(gold_rows)
    candidates = []
    for item_key in common_keys:
        image = image_rows[item_key]
        predicted = predicted_rows[item_key]
        gold = gold_rows[item_key]
        if category(image["question"]) != args.category:
            continue
        candidates.append(
            {
                "index": image["index"],
                "frame_json": image["frame_json"],
                "node_id": image["node_id"],
                "question": image["question"],
                "reference": image["reference"],
                "image_only_prediction": image["prediction"],
                "predicted_parent_prediction": predicted["prediction"],
                "gold_parent_prediction": gold["prediction"],
                "image_only_f1": image["token_f1"],
                "predicted_parent_f1": predicted["token_f1"],
                "gold_parent_f1": gold["token_f1"],
                "reference_action": normalize_action(image["question"], image["reference"]),
                "image_only_action": normalize_action(image["question"], image["prediction"]),
                "predicted_parent_action": normalize_action(
                    image["question"], predicted["prediction"]
                ),
                "gold_parent_action": normalize_action(
                    image["question"], gold["prediction"]
                ),
            }
        )

    if not candidates:
        raise ValueError(f"No aligned rows found for category {args.category!r}")

    if args.num_cases < 1:
        raise ValueError("--num-cases must be at least 1")

    action_recovery_cases = [
        row
        for row in candidates
        if row["reference_action"] != "UNKNOWN"
        and row["gold_parent_action"] == row["reference_action"]
        and row["predicted_parent_action"] == row["reference_action"]
        and row["image_only_action"] != row["reference_action"]
    ]
    successful_action_cases = [
        row
        for row in candidates
        if row["reference_action"] != "UNKNOWN"
        and row["gold_parent_action"] == row["reference_action"]
        and row["predicted_parent_action"] == row["reference_action"]
    ]
    success_pool = action_recovery_cases or successful_action_cases or candidates
    success_pool = sorted(
        success_pool,
        key=lambda row: (
            row["predicted_parent_f1"] - row["image_only_f1"],
            row["gold_parent_f1"] - row["image_only_f1"],
        ),
        reverse=True,
    )

    def select_distinct(rows: list[dict], count: int, excluded_keys=None, excluded_routes=None):
        excluded_keys = excluded_keys or set()
        excluded_routes = excluded_routes or set()
        selected = []
        selected_keys = set(excluded_keys)
        selected_routes = set(excluded_routes)
        for prefer_new_route in (True, False):
            for row in rows:
                row_key = (row["index"], row["frame_json"], row["node_id"])
                row_route = route_group(row["frame_json"])
                if row_key in selected_keys:
                    continue
                if prefer_new_route and row_route in selected_routes:
                    continue
                selected.append(row)
                selected_keys.add(row_key)
                selected_routes.add(row_route)
                if len(selected) >= count:
                    return selected
        return selected

    successes = select_distinct(success_pool, args.num_cases)
    success_keys = {
        (row["index"], row["frame_json"], row["node_id"])
        for row in successes
    }
    success_routes = {route_group(row["frame_json"]) for row in successes}
    action_failure_candidates = [
        row
        for row in candidates
        if row["reference_action"] != "UNKNOWN"
        and row["gold_parent_action"] == row["reference_action"]
        and row["predicted_parent_action"] != row["reference_action"]
        and row["image_only_action"] == row["reference_action"]
    ]
    if not action_failure_candidates:
        action_failure_candidates = [
            row
            for row in candidates
            if row["reference_action"] != "UNKNOWN"
            and row["gold_parent_action"] == row["reference_action"]
            and row["predicted_parent_action"] != row["reference_action"]
        ]
    if not action_failure_candidates:
        raise ValueError(
            "Could not find a case where predicted parent context changes the "
            "final semantic action. Do not label the current examples as action failures."
        )
    failure_pool = sorted(
        action_failure_candidates,
        key=lambda row: row["gold_parent_f1"] - row["predicted_parent_f1"],
        reverse=True,
    )
    failures = select_distinct(
        failure_pool,
        args.num_cases,
        excluded_keys=success_keys,
        excluded_routes=success_routes,
    )
    if not failures:
        raise ValueError("Could not select distinct failure cases")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for index, row in enumerate(successes, start=1):
        cases.append(
            render_case(
                f"case_success_{index:02d}",
                row,
                args.image_root,
                args.output_dir,
                parent_predictions,
            )
        )
    for index, row in enumerate(failures, start=1):
        cases.append(
            render_case(
                f"case_failure_{index:02d}",
                row,
                args.image_root,
                args.output_dir,
                parent_predictions,
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
    markdown_path = args.output.with_suffix(".md")
    write_markdown(cases, markdown_path)
    print(f"Saved case studies to {args.output}")
    print(f"Saved case study Markdown to {markdown_path}")
    for case in cases:
        print(f"\n{case['label']}")
        print(f"Frame: {case['frame_json']}")
        print(f"Node: {case['node_id']}")
        print(f"Parent nodes: {case['parent_count']}")
        print(f"Image-only F1: {case['image_only_f1']:.3f}")
        print(f"Predicted-parent F1: {case['predicted_parent_f1']:.3f}")
        print(f"Gold-parent F1: {case['gold_parent_f1']:.3f}")
        print(f"Reference action: {case['reference_action']}")
        print(f"Image-only action: {case['image_only_action']}")
        print(f"Predicted-parent action: {case['predicted_parent_action']}")
        print(f"Gold-parent action: {case['gold_parent_action']}")
        print(f"Front image: {case['front_image']}")
        print(f"Graph image: {case['graph_image']}")


if __name__ == "__main__":
    main()

