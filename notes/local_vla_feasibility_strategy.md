# Local VLA Feasibility Strategy

## Planned Date
22 September 2026

## Catch-up Completion Date
23 September 2026

## Thesis
Improving Causal Reasoning–Action Faithfulness in Vision–Language–Action Models for Robotic Manipulation

## 1. Motivation

The original experimental plan used OpenVLA-7B as the principal VLA
backbone.

The local machine contains an NVIDIA RTX 3050 Laptop GPU with
approximately 3.68 GiB usable VRAM.

Previous OpenVLA integration work established that this hardware is not
appropriate for the intended OpenVLA-7B BF16 experiments.

External high-memory GPU access was investigated but was not available
in time.

The research therefore requires a compute-constrained experimental path
that preserves the central causal reasoning-action research question.

## 2. Local Hardware

GPU:
NVIDIA GeForce RTX 3050 Laptop GPU

GPU memory:
4096 MiB physical
approximately 3.68 GiB reported by PyTorch

System RAM:
14 GiB

Available system memory during audit:
approximately 11 GiB

Available storage:
approximately 47 GiB

## 3. Existing Research Environment

The existing causal_vla environment remains operational and contains:

Python 3.10.13
PyTorch 2.2.0+cu121
Transformers 4.40.1
NumPy 1.26.4
MuJoCo 2.3.7
Robosuite 1.4.1
LIBERO 0.1.0

This environment must remain unchanged because it contains the completed
OpenVLA and causal evaluation infrastructure.

## 4. Existing Experimental Evidence

Completed research artifacts include:

Day 4:
- structured reasoning representation
- atomic interventions
- faithfulness metrics
- paired LIBERO intervention experiment

Day 5:
- canonical TrialRecord
- multi-state paired evaluation
- automatic control validation
- aggregate intervention analysis

Day 6:
- OpenVLA policy adapter
- official inference-contract validation
- remote execution runner
- evaluator compatibility validation

## 5. Lightweight Learned VLA Candidate

A LIBERO-specific SmolVLA checkpoint was identified:

HuggingFaceVLA/smolvla_libero

Pinned checkpoint revision:

6721902bc4d61e50a3bfdb11dfb4cb626f05d102

Model weight file size:

1,218,047,032 bytes

The checkpoint expects:

observation.images.image:
3 x 256 x 256

observation.images.image2:
3 x 256 x 256

observation.state:
8

action:
7

Underlying VLM:

HuggingFaceTB/SmolVLM2-500M-Instruct

## 6. LIBERO Observation Compatibility

The existing simulator was tested using:

libero_spatial
task 0
initial state 0

Verified raw observations:

agentview_image:
256 x 256 x 3 uint8

robot0_eye_in_hand_image:
256 x 256 x 3 uint8

robot0_eef_pos:
3 values

robot0_eef_quat:
4 values

robot0_gripper_qpos:
2 values

robot0_joint_pos:
7 values

The required 8-D SmolVLA state representation is constructed from:

3-D end-effector position
+
3-D axis-angle orientation converted from quaternion
+
2-D gripper joint positions

The LIBERO processor also applies the required camera-orientation
conversion before model inference.

## 7. Software Isolation

The modern LeRobot software stack is incompatible with the package
versions pinned in causal_vla.

Therefore SmolVLA experimentation will use a separate environment.

The existing causal_vla environment will not be upgraded or modified.

## 8. Dataset Status

The existing thesis LIBERO data directory does not contain training
demonstrations.

This does not block inference with a pretrained SmolVLA checkpoint.

Demonstration data will only be downloaded if later training or
fine-tuning requires it.

## 9. Scientific Role of SmolVLA

SmolVLA will initially serve as a lightweight learned VLA baseline and
local experimental vehicle.

It is not automatically a reasoning-conditioned VLA.

Therefore standard SmolVLA inference alone cannot establish causal
reasoning-action faithfulness.

A later reasoning-conditioned policy must expose reasoning as an
independent input variable so that reasoning can be intervened on while
holding observation and task instruction fixed.

## 10. Relationship to OpenVLA

OpenVLA remains part of the research architecture and completed
integration work.

SmolVLA results and OpenVLA results must not be treated as
interchangeable.

If suitable high-memory compute becomes available later, the existing
OpenVLA remote runner can be used without redesigning the experimental
framework.

## 11. Feasibility Decision

The SmolVLA checkpoint is:

- small enough to store locally
- observation-compatible with LIBERO
- action-compatible with LIBERO
- suitable for an isolated local inference feasibility test

However, successful inference within approximately 3.68 GiB GPU memory
has not yet been established.

The next experiment will therefore measure actual model loading and
inference memory rather than assuming feasibility from checkpoint size.

## Day 7 Conclusion

A practical compute-constrained continuation strategy has been
established without changing the thesis research question or damaging
the completed OpenVLA environment.
