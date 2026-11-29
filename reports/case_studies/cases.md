# Two CARLA Graph-Reasoning Case Studies

The success case is selected by the largest gold-context improvement over image-only. 
The failure case is selected by the largest gold-context improvement over predicted-parent context.

## Successful graph assistance

- Frame: `data/carla/drivelm_carla_vqas/Town13/AccidentTwoWays/Route14_Rep1/0099.json`
- Target node: `6:0`
- Parent QA nodes: 8
- Image-only F1: `0.202`
- Predicted-parent F1: `0.206`
- Gold-parent F1: `1.000`

**Question:** Does the ego vehicle need to brake? Why?

**Reference:** There is no reason for the ego vehicle to brake.

### Front-camera frame

![Front-camera frame](figures/case_success_front.jpg)

### QA graph

**Gold parent answers:**  

![Gold QA graph](figures/case_success_gold_graph.png)

**Predicted parent answers:**  

![Predicted QA graph](figures/case_success_predicted_graph.png)

### Model outputs

**Image only:** There is no reason for the ego vehicle to brake. The ego vehicle should brake because of the navy car that is to the front of it. The navy car should stop because of the black car that is to the front of it. There is no reason for the black car to brake. There is no reason for the navy car to brake. There is no reason for the black car to brake. There is no reason for the navy car to brake. There is no reason for

**Predicted parent context:** There is no reason for the ego vehicle to brake. The ego vehicle should brake because of the navy SUV that is to the front of it. The navy SUV is not moving. It is driving. The ego vehicle should brake because of the navy SUV that is to the front of it. The navy SUV is not moving. It is driving. The ego vehicle should brake because of the navy SUV that is to the front of it. The navy SUV is not moving. It is

**Gold parent context:** There is no reason for the ego vehicle to brake.

## Predicted-context error propagation

- Frame: `data/carla/drivelm_carla_vqas/Town13/AccidentTwoWays/Route13_Rep0/0130.json`
- Target node: `6:0`
- Parent QA nodes: 8
- Image-only F1: `0.204`
- Predicted-parent F1: `0.099`
- Gold-parent F1: `1.000`

**Question:** Does the ego vehicle need to brake? Why?

**Reference:** There is no reason for the ego vehicle to brake.

### Front-camera frame

![Front-camera frame](figures/case_failure_front.jpg)

### QA graph

**Gold parent answers:**  

![Gold QA graph](figures/case_failure_gold_graph.png)

**Predicted parent answers:**  

![Predicted QA graph](figures/case_failure_predicted_graph.png)

### Model outputs

**Image only:** There is no reason for the ego vehicle to brake. The ego vehicle should brake because of the maroon car that is to the front of it. The ego vehicle should brake because of the accident that might happen to it. There is no accident that might happen to the ego vehicle. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the ego vehicle to brake. There is no reason for the

**Predicted parent context:** The ego vehicle should stop because of the dark green car that is to the front of it. The ego vehicle should stop because of the dark green car that is to the front of it. The ego vehicle should stop because of the dark green car that is to the front of it. The ego vehicle should stop because of the dark green car that is to the front of it. The ego vehicle should stop because of the dark green car that is to the front of it. The

**Gold parent context:** There is no reason for the ego vehicle to brake.
