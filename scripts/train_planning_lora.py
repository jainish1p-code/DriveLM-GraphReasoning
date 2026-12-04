#!/usr/bin/env python3
"""Train Qwen2-VL QLoRA and stop before saving if training becomes non-finite."""

import argparse
import math
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

from qwen_data import PlanningDataset, PlanningQwenCollator


TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_steps, args.gradient_accumulation_steps, args.image_size) < 1:
        parser.error("max-steps, gradient-accumulation-steps and image-size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be positive and finite")
    return args


def move_to_cuda(batch):
    return {key: value.to("cuda", non_blocking=True) if hasattr(value, "to") else value
            for key, value in batch.items()}


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose an empty checkpoint directory: {output_dir}")
    torch.manual_seed(args.seed)

    dataset = PlanningDataset(args.train_jsonl)
    limit = len(dataset) if args.max_samples <= 0 else min(args.max_samples, len(dataset))
    if not limit:
        raise ValueError(f"Training manifest is empty: {args.train_jsonl}")
    dataset = Subset(dataset, list(range(limit)))

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_id, quantization_config=quantization_config,
        device_map="auto", torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=TARGET_MODULES,
    ))
    model.print_trainable_parameters()
    processor = AutoProcessor.from_pretrained(args.model_id)
    loader = DataLoader(
        dataset, batch_size=1, shuffle=args.shuffle,
        collate_fn=PlanningQwenCollator(processor, image_size=args.image_size), pin_memory=True,
    )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=args.learning_rate, weight_decay=0.01)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    completed_steps = micro_steps = 0
    running_loss = 0.0

    while completed_steps < args.max_steps:
        for batch in loader:
            if not bool(batch["labels"][:, 1:].ne(-100).any().item()):
                raise ValueError(f"No supervised next tokens in microbatch {micro_steps + 1}")
            batch = move_to_cuda(batch)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
                scaled_loss = loss / args.gradient_accumulation_steps
            loss_value = loss.detach().item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite loss before backward at microbatch {micro_steps + 1}")
            scaled_loss.backward()
            running_loss += loss_value
            micro_steps += 1
            if micro_steps % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                completed_steps += 1
                print(
                    f"step={completed_steps}/{args.max_steps} "
                    f"loss={running_loss / args.gradient_accumulation_steps:.4f} "
                    f"gpu_peak={torch.cuda.max_memory_allocated() / 1024**3:.2f}GB",
                    flush=True,
                )
                running_loss = 0.0
                torch.cuda.reset_peak_memory_stats()
                if completed_steps >= args.max_steps:
                    break

    with torch.no_grad():
        if any(not torch.isfinite(parameter).all().item() for parameter in parameters):
            raise RuntimeError("Non-finite adapter weights before checkpoint save")
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Saved LoRA adapter to {output_dir}")


if __name__ == "__main__":
    main()
