#!/usr/bin/env bash
# Run from the DriveLM-GraphReasoning root, inside tmux, on one idle A100.
set -euo pipefail
source .venv/bin/activate

planning=data/manifests/planning_validation.jsonl
parent_train=data/manifests/parent_variants/parent_image_only_train.jsonl
parent_val=data/manifests/parent_variants/parent_image_only_validation.jsonl
planner=checkpoints/planning-eos-corrected-100
results=reports/carla_parent_eos_pilot_clean
for required in "$planning" "$parent_train" "$parent_val" "$planner/adapter_model.safetensors"; do
    if [[ ! -s "$required" ]]; then
        echo "Missing input: $required" >&2
        exit 1
    fi
done
if [[ -e "$results" ]]; then
    echo "Results directory already exists: $results" >&2
    exit 1
fi
mkdir -p "$results"
python -u scripts/carla_rerun.py filter-training-answers --input "$parent_train" \
    --output "$results/parents_train_nonblank.jsonl" 2>&1 | tee "$results/train_manifest_audit.log"
python -u scripts/carla_rerun.py select-parents --manifest "$planning" \
    --parent-manifest "$parent_val" --per-route 12 --seed 42 \
    --output "$results/parents_validation.jsonl"

train_args=(
    --train-jsonl "$results/parents_train_nonblank.jsonl" --max-steps 100 --max-samples 0
    --gradient-accumulation-steps 4 --shuffle --seed 42
)
python -u scripts/train_planning_lora.py "${train_args[@]}" \
    --output-dir checkpoints/parent-eos-control-clean-100 2>&1 | tee "$results/train_control.log"
python -u scripts/carla_rerun.py train-with-eos -- "${train_args[@]}" \
    --output-dir checkpoints/parent-eos-corrected-clean-100 2>&1 | tee "$results/train_corrected.log"

parent_count=$(wc -l < "$results/parents_validation.jsonl")
for condition in control corrected; do
    python -u scripts/evaluate_planning_lora.py \
        --adapter "checkpoints/parent-eos-$condition-clean-100" --num-samples "$parent_count" \
        --jsonl "$results/parents_validation.jsonl" --output "$results/parents_$condition.jsonl" \
        2>&1 | tee "$results/parents_$condition.log"
    python -u scripts/carla_rerun.py dedup-diagnostic \
        --manifest "$planning" --parents "$results/parents_$condition.jsonl" \
        --adapter "$planner" --per-route 12 --seed 42 --expect-rows 84 --raw-only \
        --output "$results/planning_$condition" 2>&1 | tee "$results/planning_$condition.log"
done
python scripts/carla_rerun.py compare-parent-answers --output "$results/parent_comparison.json" \
    --predictions "$results/parents_control.jsonl" "$results/parents_corrected.jsonl"
python scripts/carla_rerun.py compare --output "$results/planning_comparison.json" \
    --runs "$results/planning_control" "$results/planning_corrected" \
    | tee "$results/planning_comparison.txt"
python scripts/carla_rerun.py paired-effect --control "$results/planning_control" \
    --corrected "$results/planning_corrected" --output "$results/planning_paired_effect.json"
