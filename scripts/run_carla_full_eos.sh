#!/usr/bin/env bash
# Run from the DriveLM-GraphReasoning root, inside tmux.
set -euo pipefail
source .venv/bin/activate

manifest=data/manifests/planning_validation.jsonl
parents=reports/parent_predictions_full.jsonl
image_train=data/manifests/variants/planning_image_only_train.jsonl
control=checkpoints/planning-eos-control-100
corrected=checkpoints/planning-eos-corrected-100
image=checkpoints/planning-image-eos-corrected-100
results=reports/carla_eos_full

for required in "$manifest" "$parents" "$image_train" \
    "$control/adapter_model.safetensors" "$corrected/adapter_model.safetensors"; do
    if [[ ! -s "$required" ]]; then
        echo "Missing input: $required" >&2
        exit 1
    fi
done
mkdir -p "$results"
python scripts/validate_training_variants.py --variant-dir data/manifests/variants \
    2>&1 | tee "$results/preflight.log"

evaluate() {
    local name="$1" adapter="$2" context="$3"
    local output="$results/$name"
    shift 3
    if [[ -s "$output/summary.json" && -s "$output/paired_predictions.jsonl" ]]; then
        echo "Using completed evaluation: $output"
        return
    fi
    python -u scripts/carla_rerun.py dedup-diagnostic \
        --manifest "$manifest" --adapter "$adapter" --context "$context" \
        --all-rows --expect-rows 3673 --raw-only --output "$output" "$@" \
        2>&1 | tee "$results/$name.log"
}

evaluate control_predicted "$control" predicted --parents "$parents"
evaluate corrected_predicted "$corrected" predicted --parents "$parents"

if [[ ! -s "$image/adapter_model.safetensors" || ! -s "$image/adapter_config.json" ]]; then
    python -u scripts/carla_rerun.py train-with-eos -- \
        --train-jsonl "$image_train" --output-dir "$image" \
        --max-steps 100 --max-samples 0 --gradient-accumulation-steps 4 \
        --shuffle --seed 42 2>&1 | tee "$results/train_image.log"
fi

evaluate corrected_image "$image" image
evaluate corrected_gold "$corrected" gold

python -u scripts/carla_rerun.py compare --output "$results/comparison.json" --runs \
    "$results/control_predicted" "$results/corrected_predicted" \
    "$results/corrected_image" "$results/corrected_gold" | tee "$results/comparison.txt"
