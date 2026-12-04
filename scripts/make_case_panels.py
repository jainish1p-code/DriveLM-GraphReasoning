#!/usr/bin/env python3
"""Generate five presentation panels for each selected CARLA case study."""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1800, 1050
MARGIN = 70
DARK = "#14213d"
TEXT = "#1f2937"
MUTED = "#475569"
GREEN = "#166534"
GREEN_FILL = "#dcfce7"
RED = "#991b1b"
RED_FILL = "#fee2e2"
BLUE_FILL = "#dbeafe"
ORANGE_FILL = "#ffedd5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def font(size: int, bold: bool = False):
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


FONTS = {
    "title": font(42, True),
    "subtitle": font(28, True),
    "body": font(25),
    "small": font(21),
    "tiny": font(18),
}


def resolve_asset(value: str, repo_root: Path) -> Path:
    path = Path(value)
    if path.exists():
        return path
    candidate = repo_root / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(value)


def wrap(text: str, width: int) -> str:
    paragraphs = []
    for paragraph in str(text).splitlines():
        paragraphs.extend(textwrap.wrap(paragraph, width=width) or [""])
    return "\n".join(paragraphs)


def bounded_wrap(text: str, width: int, max_lines: int) -> str:
    lines = wrap(text, width).splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    lines = lines[:max_lines]
    last = lines[-1].rstrip(" .")
    lines[-1] = (last[: max(1, width - 3)] + "...")
    return "\n".join(lines)


def canvas(title: str, subtitle: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#f8fafc")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 105), fill=DARK)
    draw.text((MARGIN, 25), title, font=FONTS["title"], fill="white")
    if subtitle:
        draw.text((MARGIN, 125), subtitle, font=FONTS["subtitle"], fill=DARK)
    return image, draw


def panel(
    draw,
    box,
    heading: str,
    body: str,
    fill="#ffffff",
    outline="#cbd5e1",
    max_lines: int = 10,
):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=22, fill=fill, outline=outline, width=4)
    draw.text((x0 + 28, y0 + 24), heading, font=FONTS["subtitle"], fill=DARK)
    draw.multiline_text(
        (x0 + 28, y0 + 82),
        bounded_wrap(body, 48, max_lines),
        font=FONTS["body"],
        fill=TEXT,
        spacing=10,
    )


def action_style(action: str, reference: str) -> tuple[str, str, str]:
    correct = action == reference
    return (
        GREEN if correct else RED,
        GREEN_FILL if correct else RED_FILL,
        "MATCHES REFERENCE" if correct else "DIFFERS FROM REFERENCE",
    )


def save_frame(case: dict, output: Path, repo_root: Path) -> None:
    image, draw = canvas(
        "1 · Camera frame",
        f"{case['label']} · {case['frame_json']}",
    )
    front = Image.open(resolve_asset(case["front_image"], repo_root)).convert("RGB")
    front.thumbnail((980, 700))
    image.paste(front, (MARGIN, 220))
    panel(
        draw,
        (1110, 220, 1730, 760),
        "Target question",
        f"{case['question']}\n\nParent QA nodes: {case['parent_count']}\n\n"
        "The same frame and question are used in all three planning conditions.",
        fill=BLUE_FILL,
        max_lines=10,
    )
    image.save(output)


def save_action_text(
    case: dict,
    output: Path,
    action_key: str,
    heading: str,
    subtitle: str,
    answer_key: str,
    fill: str,
) -> None:
    image, draw = canvas(heading, subtitle)
    action = case[action_key]
    color, action_fill, status = action_style(action, case["reference_action"])
    panel(
        draw,
        (MARGIN, 220, 850, 820),
        "Question",
        case["question"],
        fill=fill,
    )
    panel(
        draw,
        (930, 220, 1730, 470),
        "Reference action",
        case["reference_action"],
        fill=GREEN_FILL,
        outline=GREEN,
        max_lines=4,
    )
    panel(
        draw,
        (930, 510, 1730, 820),
        "Model action",
        f"{action}\n\n{status}\n\nAnswer:\n{wrap(case[answer_key], 46)}",
        fill=action_fill,
        outline=color,
        max_lines=7,
    )
    image.save(output)


def save_action_graph(
    case: dict,
    output: Path,
    graph_key: str,
    action_key: str,
    answer_key: str,
    heading: str,
    subtitle: str,
) -> None:
    image, draw = canvas(heading, subtitle)
    graph = Image.open(resolve_asset(case[graph_key], Path.cwd())).convert("RGB")
    graph.thumbnail((1050, 720))
    image.paste(graph, (MARGIN, 210))

    action = case[action_key]
    color, action_fill, status = action_style(action, case["reference_action"])
    panel(
        draw,
        (1160, 210, 1730, 850),
        "Action comparison",
        f"Reference: {case['reference_action']}\n\n"
        f"Model action: {action}\n\n{status}\n\n"
        f"Answer:\n{wrap(case[answer_key], 30)}",
        fill=action_fill,
        outline=color,
        max_lines=12,
    )
    image.save(output)


def main() -> None:
    args = parse_args()
    repo_root = Path.cwd()
    cases_path = args.cases_json if args.cases_json.is_absolute() else repo_root / args.cases_json
    cases = json.loads(cases_path.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for case in cases:
        prefix = case["label"]
        save_frame(
            case,
            args.output_dir / f"{prefix}_01_frame.png",
            repo_root,
        )
        save_action_text(
            case,
            args.output_dir / f"{prefix}_02_reference_action.png",
            "reference_action",
            "2 · Reference action",
            "PDM-Lite reference answer for the target question",
            "reference",
            GREEN_FILL,
        )
        save_action_text(
            case,
            args.output_dir / f"{prefix}_03_image_only_action.png",
            "image_only_action",
            "3 · Image-only planning",
            "Front-camera image + target planning question",
            "image_only_prediction",
            ORANGE_FILL,
        )
        save_action_graph(
            case,
            args.output_dir / f"{prefix}_04_predicted_parent_action_graph.png",
            "predicted_graph_image",
            "predicted_parent_action",
            "predicted_parent_prediction",
            "4 · Predicted-parent planning",
            "Predicted parent QA graph + target planning question",
        )
        save_action_graph(
            case,
            args.output_dir / f"{prefix}_05_gold_parent_action_graph.png",
            "gold_graph_image",
            "gold_parent_action",
            "gold_parent_prediction",
            "5 · Gold-parent planning",
            "Gold parent QA graph + target planning question",
        )
        print(f"Generated five panels for {prefix}")


if __name__ == "__main__":
    main()
