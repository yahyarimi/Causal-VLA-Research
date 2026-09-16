# LIBERO Observation–Action Interface

## Date
17 September 2026

## Thesis
Improving Causal Reasoning–Action Faithfulness in Vision–Language–Action Models for Robotic Manipulation

---

# 1. Benchmark

Primary development benchmark:

`libero_spatial`

Number of tasks:

`10`

Initial development task:

`Task 0`

Language instruction:

> pick up the black bowl between the plate and the ramekin and place it on the plate

The task contains two visually similar black bowls. The correct target is distinguished by its spatial relationship to the plate and ramekin.

This makes the task useful for studying spatial reasoning and reasoning–action faithfulness.

---

# 2. Task Representation

LIBERO represents a task using:

- natural-language instruction
- BDDL task definition
- fixtures
- movable objects
- spatial regions
- initial semantic relationships
- formal task goal
- benchmark initial simulator states

For Task 0, the formal goal is:

`On(akita_black_bowl_1, plate_1)`

The correct target bowl is initially located in:

`between_plate_ramekin_region`

while a second visually similar bowl is located near the ramekin.

---

# 3. Initial States

Task 0 provides:

- 50 benchmark initial states
- each simulator state has shape `(92,)`

Therefore:

`init_states.shape = (50, 92)`

These states are internal MuJoCo simulator states used to reproduce identical starting conditions.

Important:

The 92-dimensional simulator state is NOT the VLA model observation.

---

# 4. Observation Interface

The LIBERO environment returned 32 observation entries.

Important observation groups:

## Robot proprioception

- `robot0_joint_pos`
- `robot0_joint_vel`
- `robot0_eef_pos`
- `robot0_eef_quat`
- `robot0_gripper_qpos`
- `robot0_gripper_qvel`
- `robot0_proprio-state`

## Visual observations

- `agentview_image`
- `robot0_eye_in_hand_image`

Both RGB observations were configured as:

`(256, 256, 3)`

for visualization experiments.

## Privileged simulator state

Examples:

- `akita_black_bowl_1_pos`
- `akita_black_bowl_1_quat`
- `akita_black_bowl_2_pos`
- `plate_1_pos`
- `glazed_rim_porcelain_ramekin_1_pos`
- relative object-to-end-effector poses
- `object-state`

These exact object states should generally be treated as evaluation information rather than VLA policy input.

---

# 5. Policy Input vs Evaluation Information

The environment exposes more information than a vision-language policy should receive.

Conceptual separation:

VLA policy input:

`RGB image + language instruction`

Possible additional robot state depends on model design.

Privileged simulator information:

`exact object positions, orientations, simulator states`

Privileged information can be used to objectively evaluate whether a generated robot action moves toward the correct physical target without giving that ground-truth information to the policy.

---

# 6. Action Interface

The action space has dimension:

`7`

with bounds:

`[-1, 1]` for every dimension.

Empirically verified action map:

| Dimension | Meaning | Positive command | Negative command |
|---|---|---|---|
| 0 | Cartesian X translation | +X | -X |
| 1 | Cartesian Y translation | +Y | -Y |
| 2 | Cartesian Z translation | +Z | -Z |
| 3 | End-effector rotation X | +rotation | -rotation |
| 4 | End-effector rotation Y | +rotation | -rotation |
| 5 | End-effector rotation Z | +rotation | -rotation |
| 6 | Gripper | close | open |

Therefore:

`a_t = [dx, dy, dz, dRx, dRy, dRz, g]`

---

# 7. Zero-Action Baseline

A zero action does not freeze the simulator perfectly.

Small state changes occur because of:

- controller settling
- gravity
- contact dynamics
- numerical integration

This means future causal-sensitivity measurements should distinguish deliberate policy response from small simulator drift.

---

# 8. First Rollout

A controlled rollout was executed containing:

- settling
- +X translation
- -X translation
- +Y translation
- -Y translation
- +Z translation
- -Z translation
- gripper closing
- gripper opening

The rollout was recorded as:

`outputs/day02/first_rollout.mp4`

The numerical trajectory was recorded as:

`outputs/day02/first_rollout_trajectory.csv`

All expected movements were visually confirmed.

---

# 9. Connection to Causal Faithfulness

The future VLA pipeline can be represented as:

`(image, instruction) -> reasoning -> action -> environment`

or:

`(o_t, l) -> r_t -> a_t -> o_(t+1)`

For causal reasoning intervention:

`a = pi(o, l, r)`

versus:

`a' = pi(o, l, do(r = r'))`

Example:

Original reasoning:

`move toward +Y`

Intervention:

`move toward -Y`

A causally faithful policy should change the relevant action component accordingly:

`a_1 > 0`

to

`a'_1 < 0`

The LIBERO privileged object coordinates can later provide objective ground truth for evaluating whether the action direction is physically consistent with the reasoning.

---

# 10. Important Experimental Principle

Future causal comparisons should use:

- same task
- same RGB observation
- same language instruction
- same benchmark initial state
- same model

while changing only the reasoning intervention whenever possible.

This supports cleaner causal interpretation of reasoning-to-action effects.
