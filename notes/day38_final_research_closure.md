# Day 38 — Final Research Closure

## Research Context

M.Sc. thesis:
**Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation**

Day 38 investigated the interface between the real
SmolVLA checkpoint, the recorded LIBERO observation,
and the Panda robot's control contract.

All four blocks conclude with offline evidence.
No successful robot behavior is claimed.

## Block 1 — Recorded Action Contract

The original LIBERO demonstration provided the
recorded Panda robot and OSC_POSE controller settings.

The episode is `demo_0`, timestep 19.
The HDF5 expert-action dataset has shape [98,7].

No expert action values were used during Day 38.

## Block 2 — Controller and Gripper Semantics

The recorded controller uses delta control.

Source-based offline tests established:

- Normalized arm input limits: [-1,1]
- Translation scaling: 0.05
- Orientation scaling: 0.5
- Panda gripper: sign-dependent cumulative state
- Installed gripper increment parameter: 0.01
- Recorded control frequency: 20 Hz
- Installed simulation timestep: 0.002 seconds
- Nominal internal control steps: 25

The saved SmolVLA prediction shape is [1,50,7].

Across the 50 predicted actions, the first six channels
have no documented input-bound violations, while the
gripper channel contains 22.

The first selected gripper prediction is
-1.0089353322982788, below the documented lower bound.

A hypothetical clipping analysis preserved all gripper
command signs, but clipping was not deployed.

Controller compatibility, actuator response and action
calibration remain unverified.

## Block 3 — Reproducibility Prerequisites

The original demonstration has two 128x128 RGB cameras.

The LOCAL inference bridge maps:

- agentview_rgb -> observation.images.image
- eye_in_hand_rgb -> observation.images.image2
- concat(ee_states, gripper_states) -> observation.state

Synthetic parity tests verified local construction:

- HWC uint8 -> CHW float32
- Divide RGB values by 255
- Bilinear resizing from 128x128 to 256x256
- 180-degree spatial flip
- Eight-dimensional state construction

SmolVLA also uses its configured internal
resize-with-padding target of 512x512.

These results verify local processing, not the
original training-data preprocessing provenance.

### BDDL discrepancy

The HDF5 references an available BDDL filename using
`pick_up_the_black_bowl...`.

The environment metadata references an unavailable
alternate filename using `pick_the_akita_black_bowl...`.

The available BDDL language and objects identify the
Akita black bowl, but equivalence to the missing
alternate definition has not been established.

### Reconstruction metadata

The original episode includes descriptors for:

- init_state: 92 float64 entries
- model_file: scalar object attribute
- num_samples: scalar int64 attribute

Only attribute descriptors were inspected.
Initialization values and model XML contents
were not read in Day 38.

Two distinct Conda environments contain the model
and simulator dependencies. Integrated execution
compatibility remains unverified.

## Block 4 — Integrated Decision

The cumulative evidence does NOT authorize a LIBERO
rollout, model-to-controller runtime adapter, or
adapter training.

G5, G6 and G7 remain UNVERIFIED.

Non-oracle reasoning generation and global enforcement
are unverified.

Adapter conditioning remains DENIED.

Training readiness remains FALSE.

Optimizer steps remain ZERO.

## Day 39 — Prioritized Research Plan

1. BDDL and initialization provenance:
   inspect and assess the original recorded artifacts,
   preserving traceability and avoiding unsupported
   substitution of task definitions.

2. Environment dependency compatibility:
   identify a reproducible environment configuration
   without modifying the verified model environment.

3. Camera and robot-state runtime continuity:
   establish requirements for a later live observation
   interface, without executing a rollout yet.

4. Model-to-controller action calibration:
   investigate gripper bounds and full action semantics
   before authorizing an adapter.

5. Checkpoint provenance and language inputs:
   investigate tokenizer and original task-instruction
   assumptions without using oracle information.

6. Causal reasoning-action gates:
   establish non-oracle reasoning and enforcement
   before considering adapter training.

## Final Decision

Day 38 is complete as an offline contract and
reproducibility investigation.

The next stage is further evidence gathering.
Actual simulator compatibility, task success and
training readiness are not established.
