#!/usr/bin/env python3
"""Score generated parent answers with normalized model log-likelihood.

This produces a confidence proxy without comparing predictions to references.
It is intended for post-hoc top-k parent filtering.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

from qwen_data import PlanningQwenCollator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-variant", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(row: dict) -> tuple[str, str]:
    return row["frame_json"], row["node_id"]


def score_answer(model, collator, row: dict, prediction: str) -> tuple[float, int]:
    scored_row = dict(row)
    scored_row["answer"] = prediction
    batch = collator([scored_row])
    batch = {name: value.to("cuda") for name, value in batch.items()}

    with torch.inference_mode():
        output = model(**batch, use_cache=False)

    # Causal language modeling: position t predicts token t+1.
    logits = output.logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    if not bool(mask.any()):
        return float("-inf"), 0

    log_probs = torch.log_softmax(logits, dim=-1)
    safe_labels = labels.masked_fill(~mask, 0)
    token_scores = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    selected = token_scores[mask]
    return float(selected.mean().item()), int(selected.numel())


def main() -> None:
    args = parse_args()
    variant_rows = load_jsonl(args.parent_variant)
    prediction_rows = load_jsonl(args.predictions)
    predictions = {key(row): row["prediction"] for row in prediction_rows}
    prediction_rows_by_key = {key(row): row for row in prediction_rows}

    missing = [key(row) for row in variant_rows if key(row) not in predictions]
    if missing:
        raise ValueError(f"Missing {len(missing)} predictions; first={missing[0]}")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_id,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model_id)
    collator = PlanningQwenCollator(processor, image_size=args.image_size)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for position, row in enumerate(variant_rows, start=1):
            prediction = predictions[key(row)]
            mean_logprob, token_count = score_answer(model, collator, row, prediction)
            output = dict(prediction_rows_by_key[key(row)])
            output["mean_token_logprob"] = mean_logprob
            output["scored_token_count"] = token_count
            output["confidence_definition"] = "mean conditional log-probability of generated answer tokens"
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")
            if position == 1 or position % args.log_every == 0 or position == len(variant_rows):
                print(f"[{position}/{len(variant_rows)}] mean_logprob={mean_logprob:.4f}")

    print(f"Saved scored parent predictions to {args.output}")


if __name__ == "__main__":
    main()
