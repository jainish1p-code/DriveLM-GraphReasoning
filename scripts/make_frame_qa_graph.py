#!/usr/bin/env python3
"""List every QA pair in one CARLA frame and draw its complete QA graph."""

from __future__ import annotations

import argparse
import json
import shutil
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


TASK_ORDER = ["perception", "prediction", "planning"]
TASK_COLORS = {
    "perception": "#dcfce7",
    "prediction": "#ffedd5",
    "planning": "#ede9fe",
}


def references(value: object) -> list[tuple[int, int]]:
    if value in (None, -1):
        return []
    return [tuple(int(part) for part in ref) for ref in value]  # type: ignore[arg-type]


def load_nodes(frame: dict) -> tuple[list[dict], dict[str, dict]]:
    nodes: list[dict] = []
    by_id: dict[str, dict] = {}
    by_cluster: dict[int, list[dict]] = {}

    # This follows the same node-ID convention used by the project's report
    # and manifest scripts: node IDs are cluster:local-index.
    for task in TASK_ORDER:
        for item in frame.get("QA", {}).get(task, []):
            node = {
                "task": task,
                "question": item.get("Q", ""),
                "answer": item.get("A", ""),
                "cluster": item.get("cluster"),
                "layer": item.get("layer"),
                "con_up": references(item.get("con_up")),
                "con_down": references(item.get("con_down")),
            }
            by_cluster.setdefault(node["cluster"], []).append(node)
            nodes.append(node)

    for cluster, cluster_nodes in by_cluster.items():
        for index, node in enumerate(cluster_nodes):
            node["node_id"] = f"{cluster}:{index}"
            by_id[node["node_id"]] = node
    return nodes, by_id


def get_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def short(text: str, width: int = 70) -> str:
    text = " ".join(str(text).split())
    if len(text) <= width:
        return text
    return text[: width - 3].rstrip() + "..."


def resolve_image(image_ref: str, image_root: Path) -> Path:
    parts = Path(image_ref).parts
    if "data" in parts:
        relative = Path(*parts[parts.index("data") + 1 :])
    else:
        relative = Path(image_ref)
    return image_root / relative


def save_text(frame: dict, nodes: list[dict], output: Path) -> None:
    lines = [
        "DriveLM CARLA frame QA audit",
        "============================",
        f"Frame JSON: {frame.get('_frame_json', '')}",
        "",
        "This file lists the complete QA contents of one frame. The graph fields",
        "con_up and con_down are included for every node.",
        "",
    ]

    for task in TASK_ORDER:
        task_nodes = [node for node in nodes if node["task"] == task]
        lines.append(f"=== {task.upper()} ({len(task_nodes)} records) ===")
        if not task_nodes:
            lines.append("(none)")
        for node in task_nodes:
            lines.extend(
                [
                    f"[{node['node_id']}] cluster={node['cluster']} layer={node['layer']}",
                    f"Q: {node['question']}",
                    f"A: {node['answer']}",
                    f"con_up: {node['con_up']}",
                    f"con_down: {node['con_down']}",
                    "",
                ]
            )

    output.write_text("\n".join(lines), encoding="utf-8")


def draw_graph(nodes: list[dict], by_id: dict[str, dict], output: Path) -> None:
    grouped = {task: [n for n in nodes if n["task"] == task] for task in TASK_ORDER}
    active_tasks = [task for task in TASK_ORDER if grouped[task]]
    columns = max(1, len(active_tasks))
    card_width = 560
    card_height = 155
    x_gap = 35
    y_gap = 28
    margin_x = 35
    margin_y = 100
    width = margin_x * 2 + columns * card_width + (columns - 1) * x_gap
    rows = max((len(grouped[task]) for task in active_tasks), default=1)
    height = margin_y + 70 + rows * (card_height + y_gap) + 80

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    fonts = {
        "title": get_font(22, bold=True),
        "heading": get_font(34, bold=True),
        "body": get_font(16),
        "small": get_font(14),
    }
    draw.text((margin_x, 25), "Complete DriveLM QA graph for one frame", font=fonts["heading"], fill="#111827")

    positions: dict[str, tuple[int, int, int, int]] = {}
    for col, task in enumerate(active_tasks):
        x = margin_x + col * (card_width + x_gap)
        draw.text((x, 75), f"{task.upper()} ({len(grouped[task])})", font=fonts["title"], fill="#111827")
        for row, node in enumerate(grouped[task]):
            y = margin_y + row * (card_height + y_gap)
            box = (x, y, x + card_width, y + card_height)
            positions[node["node_id"]] = box

    edges: set[tuple[str, str]] = set()
    for node in nodes:
        for ref in node["con_up"] + node["con_down"]:
            target_id = f"{ref[0]}:{ref[1]}"
            if target_id not in by_id or target_id == node["node_id"]:
                continue
            edge = tuple(sorted((node["node_id"], target_id)))
            edges.add(edge)

    # Draw links first so cards remain readable.
    for left_id, right_id in sorted(edges):
        left = positions[left_id]
        right = positions[right_id]
        start = ((left[0] + left[2]) // 2, (left[1] + left[3]) // 2)
        end = ((right[0] + right[2]) // 2, (right[1] + right[3]) // 2)
        draw.line([start, end], fill="#94a3b8", width=2)

    for node in nodes:
        box = positions[node["node_id"]]
        draw.rounded_rectangle(
            box,
            radius=14,
            fill=TASK_COLORS.get(node["task"], "#f3f4f6"),
            outline="#334155",
            width=2,
        )
        x0, y0, _, _ = box
        title = f"{node['node_id']} · layer {node['layer']}"
        draw.text((x0 + 14, y0 + 10), title, font=fonts["title"], fill="#111827")
        q_lines = textwrap.wrap("Q: " + short(node["question"], 82), width=57)[:2]
        a_lines = textwrap.wrap("A: " + short(node["answer"], 82), width=57)[:2]
        y = y0 + 48
        for line in q_lines + a_lines:
            draw.text((x0 + 14, y), line, font=fonts["body"], fill="#1f2937")
            y += 23

    draw.text(
        (margin_x, height - 45),
        f"Edges shown: {len(edges)} · Colors: perception green, prediction orange, planning purple",
        font=fonts["small"],
        fill="#475569",
    )
    canvas.save(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("frame_json", type=Path)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = json.loads(args.frame_json.read_text(encoding="utf-8"))
    frame["_frame_json"] = str(args.frame_json)
    nodes, by_id = load_nodes(frame)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    text_output = args.output_dir / "frame_qa_by_category.txt"
    graph_output = args.output_dir / "frame_qa_graph.png"
    front_output = args.output_dir / "frame_front.jpg"
    save_text(frame, nodes, text_output)
    draw_graph(nodes, by_id, graph_output)
    image_ref = frame.get("image_paths", {}).get("CAM_FRONT")
    if image_ref:
        image_path = resolve_image(image_ref, args.image_root)
        if not image_path.exists():
            raise FileNotFoundError(f"Front image not found: {image_path}")
        shutil.copy2(image_path, front_output)
    counts = {task: sum(node["task"] == task for node in nodes) for task in TASK_ORDER}
    print(f"Frame: {args.frame_json}")
    print(f"QA records: {len(nodes)}")
    print(f"Counts: {counts}")
    print(f"Saved QA listing: {text_output}")
    print(f"Saved graph: {graph_output}")
    print(f"Saved front image: {front_output}")


if __name__ == "__main__":
    main()
