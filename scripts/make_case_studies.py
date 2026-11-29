#!/usr/bin/env python3
"""Select and render successful and failed graph-context case studies."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from make_report_figures import draw_graph, load_nodes, resolve_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-only", type=Path, required=True)
    parser.add_argument("--predicted-parent", type=Path, required=True)
    parser.add_argument("--gold-parent", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--category", default="brake")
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
) -> dict:
    frame_path = Path(row["frame_json"])
    frame_data = json.loads(frame_path.read_text())
    target, parents = resolve_parents(frame_data, row["node_id"])
    front_path = resolve_image(frame_data["image_paths"]["CAM_FRONT"], image_root)

    front_output = output_dir / f"{label}_front.jpg"
    graph_output = output_dir / f"{label}_graph.png"
    shutil.copy2(front_path, front_output)
    draw_graph(target, parents, graph_output)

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
        "parent_count": len(parents),
        "front_image": str(front_output),
        "graph_image": str(graph_output),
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
        label = "Successful graph assistance" if case["label"] == "case_success" else "Predicted-context error propagation"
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
                f"![QA graph](figures/{Path(case['graph_image']).name})",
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
            }
        )

    if not candidates:
        raise ValueError(f"No aligned rows found for category {args.category!r}")

    success = max(candidates, key=lambda row: row["gold_parent_f1"] - row["image_only_f1"])
    success_key = (success["index"], success["frame_json"], success["node_id"])
    failure_candidates = [
        row
        for row in candidates
        if (row["index"], row["frame_json"], row["node_id"]) != success_key
    ]
    if not failure_candidates:
        raise ValueError("Could not select two distinct case-study frames")
    failure = max(
        failure_candidates,
        key=lambda row: row["gold_parent_f1"] - row["predicted_parent_f1"],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        render_case("case_success", success, args.image_root, args.output_dir),
        render_case("case_failure", failure, args.image_root, args.output_dir),
    ]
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
        print(f"Front image: {case['front_image']}")
        print(f"Graph image: {case['graph_image']}")


if __name__ == "__main__":
    main()

