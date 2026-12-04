"""Export matched camera frames, direct graph parents, and fixed-mask answers."""

import argparse
import json
from pathlib import Path
import shutil


CASES = {
    "recovery": ("Route23_Rep0/0010.json", "1:1"),
    "regression": ("Route23_Rep0/0019.json", "6:0"),
}
ALTERNATIVES = {
    "recovery_alternate": ("Route23_Rep0/0012.json", "1:1"),
    "regression_same_question": ("Route23_Rep0/0015.json", "1:1"),
    "regression_other_route": ("Route14_Rep0/0029.json", "6:0"),
}
CONDITIONS = ("corrected_image", "corrected_predicted", "corrected_gold")


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def key(row):
    return row["frame_json"], row["node_id"]


def index(rows):
    result = {key(row): row for row in rows}
    if len(rows) != len(result):
        raise ValueError("Duplicate frame and node keys")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/planning_validation.jsonl"))
    parser.add_argument("--parents", type=Path, default=Path("reports/parent_predictions_full.jsonl"))
    parser.add_argument("--evaluations", type=Path, default=Path("reports/carla_eos_full"))
    parser.add_argument("--output", type=Path, default=Path("reports/presentation_validation_cases"))
    parser.add_argument("--with-alternatives", action="store_true",
                        help="Include three shortlist frames for visual inspection.")
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)
    parents = index(load_jsonl(args.parents))
    outputs = {name: index(load_jsonl(args.evaluations / name / "paired_predictions.jsonl"))
               for name in CONDITIONS}
    results, image_sources = {}, {}
    cases = {**CASES, **ALTERNATIVES} if args.with_alternatives else CASES
    for label, (suffix, node_id) in cases.items():
        matches = [row for row in rows if row["frame_json"].endswith("/" + suffix)
                   and row["node_id"] == node_id]
        if len(matches) != 1:
            raise ValueError(f"Expected one planning record for {suffix}#{node_id}, found {len(matches)}")
        target = matches[0]
        image_sources[label] = Path(target["image_path"])
        if not image_sources[label].is_file():
            raise FileNotFoundError(image_sources[label])
        links = []
        for node in target["parent_context"]:
            parent = parents[target["frame_json"], node["node_id"]]
            if (node["question"], node["answer"]) != (parent["question"], parent["reference"]):
                raise ValueError(f"Parent question or reference mismatch for {key(parent)}")
            links.append({
                "node_id": node["node_id"], "task": node["task"], "question": node["question"],
                "gold_answer": node["answer"], "predicted_answer": parent["prediction"],
            })

        predictions = {}
        for name, by_key in outputs.items():
            row = by_key[key(target)]
            if (target["question"], target["answer"]) != (row["question"], row["reference"]):
                raise ValueError(f"Planning reference mismatch for {name} {key(target)}")
            predictions[name] = {
                "answer": row["raw"]["prediction"], "action": row["raw"]["action"],
                "token_f1": row["raw"]["token_f1"], "rouge_l": row["raw"]["rouge_l"],
            }
        image_only = outputs["corrected_image"][key(target)]
        results[label] = {
            "frame_json": target["frame_json"], "image": f"{label}_front.jpg",
            "source_image": target["image_path"], "target_node_id": target["node_id"],
            "target_question": target["question"], "reference_answer": target["answer"],
            "reference_action": image_only["reference_action"], "direct_parents": links,
            "planning_outputs": predictions,
        }

    args.output.mkdir(parents=True, exist_ok=True)
    for label, source in image_sources.items():
        shutil.copyfile(source, args.output / results[label]["image"])
    (args.output / "cases.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    print(f"Exported {len(results)} matched front images and their QA data to {args.output}")
    for label, case in results.items():
        print(f"{label}: {case['frame_json']}#{case['target_node_id']} "
              f"({len(case['direct_parents'])} direct parents)")


if __name__ == "__main__":
    main()
