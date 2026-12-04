"""Controlled CARLA rerun. Copy into the GraphReasoning repository's scripts directory."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
import os
from pathlib import Path
import random
import re
from statistics import mean


SENTENCE = re.compile(r".+?(?:[.!?](?=\s|$)|$)", re.DOTALL)


def sentence_chunks(answer):
    return [match.group().strip() for match in SENTENCE.finditer(answer) if match.group().strip()]


def deduplicate_answer(answer):
    chunks = sentence_chunks(answer)
    seen = set()
    kept = []
    for chunk in chunks:
        key = " ".join(chunk.casefold().split())
        if key not in seen:
            kept.append(chunk)
            seen.add(key)
    return " ".join(kept) if len(kept) < len(chunks) else answer


def choose_rows(rows, per_route, seed):
    by_route = defaultdict(list)
    for row in rows:
        by_route[row["route_group"]].append(row)
    rng = random.Random(seed)
    return [
        row for route in sorted(by_route)
        for row in rng.sample(by_route[route], min(per_route, len(by_route[route])))
    ]


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def eos_boundary_labels(full, prefix, eos_id):
    """Return the exact assistant span, including its first EOS."""
    start = len(prefix)
    if full[:start] != prefix:
        raise ValueError("Training text differs from the generation prefix at a token boundary")
    try:
        end = full.index(eos_id, start)
    except ValueError as exc:
        raise ValueError("Assistant answer has no EOS token") from exc
    if end == start:
        raise ValueError("Empty assistant answer")
    return start, end + 1


def train_with_eos(training_args):
    import sys
    import torch
    from qwen_vl_utils import process_vision_info
    from qwen_data import PlanningQwenCollator
    import train_planning_lora as trainer

    class EOSCollator(PlanningQwenCollator):
        def __call__(self, rows):
            if len(rows) != 1:
                raise ValueError("This training entry point uses one example per batch")
            messages = self._messages(rows[0])
            images, videos = process_vision_info(messages)

            def encode(chat, add_prompt):
                text = self.processor.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=add_prompt,
                )
                return self.processor(text=[text], images=images, videos=videos,
                                      truncation=False, return_tensors="pt")

            full = encode(messages, False)
            prefix = encode(messages[:-1], True)
            try:
                start, stop = eos_boundary_labels(
                    full.input_ids[0].tolist(), prefix.input_ids[0].tolist(),
                    self.processor.tokenizer.eos_token_id,
                )
            except ValueError as exc:
                row = rows[0]
                raise ValueError(f"{row['frame_json']} node {row['node_id']}: {exc}") from exc
            labels = torch.full_like(full.input_ids, -100)
            labels[:, start:stop] = full.input_ids[:, start:stop]
            full["labels"] = labels
            return full

    trainer.PlanningQwenCollator = EOSCollator
    sys.argv = ["train_planning_lora.py", *training_args]
    trainer.main()


def diagnose(args):
    import torch
    from peft import PeftModel
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
    from build_training_variants import build_prompt
    from evaluate_planning_lora import load_rows, rouge_l, token_f1
    from evaluate_action_metrics import category, normalize_action, ACTION_CATEGORIES
    import evaluate_action_metrics as evaluator
    from audit_carla_action_outputs import CANONICAL_TEXT, audit_prediction, index

    manifest = load_rows(args.manifest)
    rows = manifest if args.all_rows else choose_rows(manifest, args.per_route, args.seed)
    if not rows:
        raise ValueError("Validation manifest is empty")
    index(rows)
    if args.expect_rows is not None and len(rows) != args.expect_rows:
        raise ValueError(f"Expected {args.expect_rows} evaluation rows, found {len(rows)}")
    parents = index(load_rows(args.parents)) if args.context == "predicted" else {}
    paired_dedup = args.context == "predicted" and not args.raw_only
    contexts = []
    for row in rows:
        context = row["parent_context"] if args.context != "image" else []
        if args.context == "predicted":
            context = [
                dict(node, answer=parents[row["frame_json"], node["node_id"]]["prediction"])
                for node in context
            ]
        contexts.append((row, context))

    args.output.mkdir(parents=True, exist_ok=True)
    predictions = args.output / "paired_predictions.jsonl"
    if predictions.exists():
        raise FileExistsError(f"Choose a fresh output directory. {predictions} already exists.")

    base = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_id, device_map="auto", torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    processor = AutoProcessor.from_pretrained(args.model_id)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])

    def generate(row, context):
        prompt_mode = "image_only" if args.context == "image" else "gold_parent_context"
        prompt = build_prompt(dict(row, parent_context=context), prompt_mode)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": row["image_path"], "resized_height": args.image_size,
             "resized_width": args.image_size},
            {"type": "text", "text": prompt},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = processor(text=[text], images=images, videos=videos, padding=True,
                           truncation=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            sequences = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
        ids = sequences[0, inputs.input_ids.shape[1]:].tolist()
        answer = processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        stop = ("eos" if ids and ids[-1] in eos_ids else
                "token_cap" if len(ids) == args.max_new_tokens else "other")
        label, flag = audit_prediction(row["question"], answer, evaluator)
        return {
            "prediction": answer, "generated_tokens": len(ids), "stop_reason": stop,
            "repeated_sentence": deduplicate_answer(answer) != answer,
            "token_f1": token_f1(row["answer"], answer), "rouge_l": rouge_l(row["answer"], answer),
            "action": label, "action_flag": flag,
        }

    finished = []
    with predictions.open("x", encoding="utf-8") as out:
        for i, (row, raw) in enumerate(contexts, 1):
            clean = ([dict(node, answer=deduplicate_answer(node["answer"])) for node in raw]
                     if paired_dedup else raw)
            raw_result = generate(row, raw)
            result = {
                **{k: row[k] for k in ("frame_json", "node_id", "route_group", "question")},
                "reference": row["answer"], "category": category(row["question"]),
                "reference_action": normalize_action(row["question"], row["answer"]),
                "parent_text_changed": clean != raw, "raw": raw_result,
            }
            if paired_dedup:
                result["deduplicated"] = generate(row, clean) if clean != raw else raw_result
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            finished.append(result)
            print(f"[{i}/{len(contexts)}] {row['route_group']} {result['category']}", flush=True)

    summary = {
        "settings": {"manifest": str(args.manifest),
                     "parent_predictions": str(args.parents) if args.parents else None,
                     "context": args.context, "all_rows": args.all_rows, "paired_dedup": paired_dedup,
                     "adapter": args.adapter, "model": args.model_id, "seed": args.seed,
                     "per_route": args.per_route, "max_new_tokens": args.max_new_tokens,
                     "image_size": args.image_size},
        "n": len(finished), "changed_prompts": sum(r["parent_text_changed"] for r in finished),
    }
    for variant in (("raw", "deduplicated") if paired_dedup else ("raw",)):
        action_rows = [r for r in finished if r["category"] in ACTION_CATEGORIES]
        action_scores = evaluator.score([
            {"question": r["question"], "reference": r["reference"],
             "prediction": CANONICAL_TEXT[r[variant]["action"]]}
            for r in action_rows
        ])
        summary[variant] = {
            **{key: mean(r[variant][key] for r in finished)
               for key in ("token_f1", "rouge_l", "repeated_sentence", "generated_tokens")},
            "stop_reasons": dict(Counter(r[variant]["stop_reason"] for r in finished)),
            "action_n": action_scores["n"],
            "action_accuracy": action_scores["accuracy"] if action_rows else None,
            "action_macro_f1": action_scores["macro_f1"] if action_rows else None,
            "action_unknown": action_scores["unknown_predictions"],
            "action_by_category": action_scores["per_category"],
            "action_by_class": action_scores["per_action"],
            "action_flags": dict(Counter(
                r[variant]["action_flag"] for r in action_rows if r[variant]["action_flag"]
            )),
        }
    if paired_dedup:
        by_route = defaultdict(list)
        for row in finished:
            by_route[row["route_group"]].append(row)
        summary["per_route_token_f1_delta"] = {
            route: mean(r["deduplicated"]["token_f1"] - r["raw"]["token_f1"] for r in group)
            for route, group in sorted(by_route.items())
        }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def compare_runs(args):
    from audit_carla_action_outputs import index

    summaries = {}
    baseline = None
    shared_settings = None
    for directory in args.runs:
        summary = json.loads((directory / "summary.json").read_text())
        with (directory / "paired_predictions.jsonl").open() as predictions:
            rows = index([json.loads(line) for line in predictions if line.strip()])
        identities = {key: (row["question"], row["reference"], row["route_group"])
                      for key, row in rows.items()}
        settings = {key: summary["settings"][key] for key in
                    ("model", "image_size", "max_new_tokens")}
        settings["all_rows"] = summary["settings"].get("all_rows", False)
        if len(rows) != summary["n"] or (baseline is not None and identities != baseline):
            raise ValueError(f"Prediction questions or references differ in {directory}")
        if shared_settings is not None and settings != shared_settings:
            raise ValueError(f"Evaluation settings differ in {directory}")
        baseline, shared_settings = identities, settings
        if directory.name in summaries:
            raise ValueError(f"Duplicate run name: {directory.name}")
        metrics = summary["raw"]
        groups = defaultdict(list)
        for row in rows.values():
            groups[row["category"]].append(row["raw"]["token_f1"])
        summary["token_f1_by_category"] = {
            category: mean(values) for category, values in sorted(groups.items())
        }
        summaries[directory.name] = summary
        accuracy, macro_f1 = metrics["action_accuracy"], metrics["action_macro_f1"]
        action_line = (f"action_acc={accuracy:.3f} action_macro_f1={macro_f1:.3f} "
                       if accuracy is not None else "")
        print(f"{directory.name:26} n={len(rows)} F1={metrics['token_f1']:.3f} "
              f"ROUGE-L={metrics['rouge_l']:.3f} {action_line}"
              f"repetition={metrics['repeated_sentence']:.1%} EOS={metrics['stop_reasons'].get('eos', 0)}")
    write_json(args.output, summaries)


def select_parents(args):
    from audit_carla_action_outputs import index

    def read(path):
        with path.open() as handle:
            return [json.loads(line) for line in handle if line.strip()]

    targets = choose_rows(read(args.manifest), args.per_route, args.seed)
    parent_rows = index(read(args.parent_manifest))
    selected = {}
    for target in targets:
        for parent in target["parent_context"]:
            key = (target["frame_json"], parent["node_id"])
            row = parent_rows[key]
            if (row["question"], row["answer"]) != (parent["question"], parent["answer"]):
                raise ValueError(f"Parent question or reference differs for {key}")
            selected[key] = row
    if not selected:
        raise ValueError("No parent questions selected")
    with args.output.open("x", encoding="utf-8") as handle:
        for row in selected.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Selected {len(selected)} unique parent questions for {len(targets)} planning targets.")


def filter_training_answers(args):
    kept, dropped = [], []
    with args.input.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            answer = row["answer"]
            if answer is not None and not isinstance(answer, str):
                raise TypeError(f"Invalid training answer for {row['frame_json']} {row['node_id']}")
            if not answer or not answer.strip():
                dropped.append((row["frame_json"], row["node_id"]))
            else:
                kept.append(line)
    if not kept:
        raise ValueError("Training manifest has no nonblank reference answers")
    with args.output.open("x", encoding="utf-8") as handle:
        for line in kept:
            handle.write(line.rstrip("\n") + "\n")
    print(f"Training rows: kept {len(kept):,}, removed {len(dropped):,} blank references")
    for frame, node in dropped[:5]:
        print(f"  Blank reference: {frame} node {node}")


def compare_parent_answers(args):
    from audit_carla_action_outputs import index

    identities = None
    results = {}
    for path in args.predictions:
        with path.open() as handle:
            rows = index([json.loads(line) for line in handle if line.strip()])
        current = {key: (row["question"], row["reference"]) for key, row in rows.items()}
        if not rows or (identities is not None and current != identities):
            raise ValueError(f"Parent prediction questions or references differ in {path}")
        identities = current
        scored = [row for row in rows.values() if row["reference"].strip()]
        if not scored:
            raise ValueError(f"No nonblank parent references in {path}")
        results[path.stem] = {
            "n": len(rows),
            "nonblank_references": len(scored),
            **{name: mean(row[name] for row in scored) for name in ("token_f1", "rouge_l")},
            "exact_match": mean(row["prediction"] == row["reference"] for row in scored),
            "repeated_sentence": mean(deduplicate_answer(row["prediction"]) != row["prediction"]
                                      for row in rows.values()),
        }
    write_json(args.output, results)
    print(json.dumps(results, indent=2))


def compare_paired_effect(args):
    from audit_carla_action_outputs import index
    from evaluate_action_metrics import ACTION_CATEGORIES

    def read(directory):
        with (directory / "paired_predictions.jsonl").open() as handle:
            return index([json.loads(line) for line in handle if line.strip()])

    control, corrected = read(args.control), read(args.corrected)
    if not control or control.keys() != corrected.keys():
        raise ValueError("Control and corrected predictions must have the same nonempty key set")
    routes = defaultdict(lambda: {"n": 0, "f1_sum": 0.0, "action_n": 0,
                                 "action_gains": 0, "action_losses": 0})
    for key, before in control.items():
        after = corrected[key]
        for field in ("question", "reference", "route_group", "category", "reference_action"):
            if before[field] != after[field]:
                raise ValueError(f"Paired predictions differ in {field} for {key}")
        route = routes[before["route_group"]]
        route["n"] += 1
        route["f1_sum"] += after["raw"]["token_f1"] - before["raw"]["token_f1"]
        if before["category"] in ACTION_CATEGORIES:
            route["action_n"] += 1
            reference = before["reference_action"]
            was_correct = before["raw"]["action"] == reference != "UNKNOWN"
            is_correct = after["raw"]["action"] == reference != "UNKNOWN"
            route["action_gains"] += is_correct and not was_correct
            route["action_losses"] += was_correct and not is_correct

    def sign_flip_p(deltas):
        # Flip each route as a unit to preserve dependence within that route.
        observed = abs(sum(deltas))
        flips = list(product((-1, 1), repeat=len(deltas)))
        return mean(
            abs(sum(sign * delta for sign, delta in zip(signs, deltas))) >= observed - 1e-12
            for signs in flips
        )

    groups = list(routes.values())
    text_deltas = [r["f1_sum"] for r in groups]
    action_deltas = [r["action_gains"] - r["action_losses"] for r in groups]
    action_n = sum(r["action_n"] for r in groups)
    results = {
        "planning_questions": len(control),
        "route_groups": len(routes),
        "token_f1_delta": sum(text_deltas) / len(control),
        "action_questions": action_n,
        "action_gains": sum(r["action_gains"] for r in groups),
        "action_losses": sum(r["action_losses"] for r in groups),
        "action_accuracy_delta": sum(action_deltas) / action_n if action_n else None,
        "exploratory_route_sign_flip_p": {
            "token_f1": sign_flip_p(text_deltas),
            "action_accuracy": sign_flip_p(action_deltas) if action_n else None,
        },
        "by_route": {
            name: {**r, "token_f1_delta": r["f1_sum"] / r["n"]}
            for name, r in sorted(routes.items())
        },
    }
    write_json(args.output, results)
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train-with-eos", add_help=False)
    training.add_argument("training_args", nargs=argparse.REMAINDER)
    diagnostic = commands.add_parser("dedup-diagnostic")
    diagnostic.add_argument("--manifest", type=Path, required=True)
    diagnostic.add_argument("--parents", type=Path)
    diagnostic.add_argument("--context", choices=("predicted", "gold", "image"), default="predicted")
    diagnostic.add_argument("--raw-only", action="store_true")
    diagnostic.add_argument("--all-rows", action="store_true")
    diagnostic.add_argument("--expect-rows", type=int)
    diagnostic.add_argument("--adapter", required=True)
    diagnostic.add_argument("--output", type=Path, required=True)
    diagnostic.add_argument("--per-route", type=int, default=12)
    diagnostic.add_argument("--seed", type=int, default=42)
    diagnostic.add_argument("--max-new-tokens", type=int, default=96)
    diagnostic.add_argument("--image-size", type=int, default=448)
    diagnostic.add_argument("--model-id", default="Qwen/Qwen2-VL-7B-Instruct")
    comparison = commands.add_parser("compare")
    comparison.add_argument("--runs", type=Path, nargs="+", required=True)
    comparison.add_argument("--output", type=Path, required=True)
    selection = commands.add_parser("select-parents")
    selection.add_argument("--manifest", type=Path, required=True)
    selection.add_argument("--parent-manifest", type=Path, required=True)
    selection.add_argument("--output", type=Path, required=True)
    selection.add_argument("--per-route", type=int, default=12)
    selection.add_argument("--seed", type=int, default=42)
    parent_comparison = commands.add_parser("compare-parent-answers")
    parent_comparison.add_argument("--predictions", type=Path, nargs="+", required=True)
    parent_comparison.add_argument("--output", type=Path, required=True)
    filter_train = commands.add_parser("filter-training-answers")
    filter_train.add_argument("--input", type=Path, required=True)
    filter_train.add_argument("--output", type=Path, required=True)
    paired = commands.add_parser("paired-effect")
    paired.add_argument("--control", type=Path, required=True)
    paired.add_argument("--corrected", type=Path, required=True)
    paired.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train-with-eos":
        train_with_eos(args.training_args[1:] if args.training_args[:1] == ["--"] else args.training_args)
    elif args.command == "compare":
        compare_runs(args)
    elif args.command == "select-parents":
        if args.per_route < 1:
            parser.error("per-route must be positive")
        select_parents(args)
    elif args.command == "compare-parent-answers":
        compare_parent_answers(args)
    elif args.command == "filter-training-answers":
        filter_training_answers(args)
    elif args.command == "paired-effect":
        compare_paired_effect(args)
    else:
        if args.context == "predicted" and args.parents is None:
            parser.error("predicted context requires --parents")
        if min(args.per_route, args.max_new_tokens, args.image_size) < 1:
            parser.error("per-route, max-new-tokens and image-size must be positive")
        diagnose(args)


if __name__ == "__main__":
    main()
