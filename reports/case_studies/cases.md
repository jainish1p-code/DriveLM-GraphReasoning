# Two CARLA Graph-Reasoning Case Studies

The success case is selected by the largest gold-context improvement over image-only. 
The failure case is selected by the largest gold-context improvement over predicted-parent context.

## Successful graph assistance

- Frame: `data/carla/drivelm_carla_vqas/Town13/AccidentTwoWays/Route23_Rep0/0016.json`
- Target node: `6:0`
- Parent QA nodes: 8
- Image-only F1: `0.082`
- Predicted-parent F1: `0.082`
- Gold-parent F1: `1.000`

**Question:** Does the ego vehicle need to brake? Why?

**Reference:** The ego vehicle should stop because of the stop sign.

### Front-camera frame

![Front-camera frame](figures/case_success_front.jpg)

### QA graph

![QA graph](figures/case_success_graph.png)

### Model outputs

**Image only:** There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle

**Predicted parent context:** There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle

**Gold parent context:** The ego vehicle should stop because of the stop sign.

## Predicted-context error propagation

- Frame: `data/carla/drivelm_carla_vqas/Town13/AccidentTwoWays/Route23_Rep0/0016.json`
- Target node: `6:0`
- Parent QA nodes: 8
- Image-only F1: `0.082`
- Predicted-parent F1: `0.082`
- Gold-parent F1: `1.000`

**Question:** Does the ego vehicle need to brake? Why?

**Reference:** The ego vehicle should stop because of the stop sign.

### Front-camera frame

![Front-camera frame](figures/case_failure_front.jpg)

### QA graph

![QA graph](figures/case_failure_graph.png)

### Model outputs

**Image only:** There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle

**Predicted parent context:** There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle

**Gold parent context:** The ego vehicle should stop because of the stop sign.
