# DriveLM Graph Reasoning

## Research question

Does adding graph-connected perception and prediction context improve a vision-language model's planning/action answers compared with using the front-camera image alone?

## Experimental conditions

1. Image-only planning: front image + planning question.
2. Gold graph context: front image + linked ground-truth upstream QA answers + planning question.
3. Predicted graph context: front image + model-generated upstream answers + planning question.

The primary model output remains free-form text. Action intent (for example, stop, brake, maintain speed, or accelerate) is an evaluation analysis, not a required canonical output format.

## Data

The project uses DriveLM-CARLA QA annotations and the corresponding PDM-Lite CARLA RGB frames. Large datasets, model caches, and checkpoints are intentionally excluded from Git.

## Current status

- CARLA graph QA archive verified.
- Pilot scenario: Town13 / AccidentTwoWays.
- Pilot size: 2,730 frames.
- Route-level split: 2,098 training frames and 632 validation frames.
- Front-camera image coverage: 100% for the pilot.
- Planning QA is the target task; the released CARLA files contain no separate behavior QA group.

## Final evaluation

The three planners below were evaluated on the same 3,673 held-out planning
questions. Action accuracy and Macro-F1 use the 2,528 direct-action questions
and the same contradiction-aware evaluator.

| Fixed-mask condition | Token F1 | ROUGE-L | Action accuracy | Action Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Image only | 0.763 | 0.747 | 71.4% | 0.483 |
| All predicted parents | 0.783 | 0.769 | 66.7% | 0.342 |
| Gold parents | 0.814 | 0.802 | 71.5% | 0.428 |

Compared with image-only, predicted parents corrected 206 action answers and
changed 326 correct answers into errors. Gold parents produced two more
correct action labels. In a matched upstream pilot, correcting the parent
predictor's training mask increased exact parent-answer matches from 178 to
219 out of 284, while all 63 scored planning action labels stayed the same.

In the original-mask filtering experiment, the same contradiction-aware
scorer gave 61.9% for all predicted parents, 65.6% for order-preserving top-4,
and 59.7% for threshold gating. The filtering results apply to the
original-mask planner. All action scores represent agreement with rule-based
references in one CARLA scenario.

### Artifacts and reproducibility

- [Final report (PDF)](reports/carla_final_paper/DriveLM_CARLA_Final_Report.pdf) and [LaTeX source (ZIP)](reports/carla_final_paper/DriveLM_CARLA_LaTeX_Source.zip)
- [Final presentation (16 slides)](reports/DriveLM_Presentation_Updated.pptx)
- [Full fixed-mask comparison](reports/carla_eos_full/comparison.json)
- [Matched parent-predictor pilot](reports/carla_parent_eos_pilot_clean/parent_comparison.json) and [paired planning outcomes](reports/carla_parent_eos_pilot_clean/planning_paired_effect.json)
- [Audited filtering results](reports/filtering/audited_comparison.json)
- [Two validation frames and exact QA examples](reports/presentation_validation_cases/cases.json)

Run the [full evaluation](scripts/run_carla_full_eos.sh) or
[parent-predictor pilot](scripts/run_carla_parent_eos_pilot.sh) from the project
root with the CARLA manifests, checkpoints, and CUDA environment prepared.
The matching inputs are checked before inference. The
[presentation builder](scripts/build_carla_presentation.py) uses the checked-in
summaries and figures. The [original report](reports/report.md) records the
earlier benchmark.
