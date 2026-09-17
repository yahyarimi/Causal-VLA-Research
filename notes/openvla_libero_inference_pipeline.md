# OpenVLA–LIBERO Inference Pipeline

## Date

18 September 2026

## Thesis

Improving Causal Reasoning–Action Faithfulness in Vision–Language–Action Models for Robotic Manipulation

---

## 1. Objective

Understand how OpenVLA transforms a LIBERO RGB observation and
language instruction into a continuous 7-D robot action.

The baseline can be written as:

(image, instruction) -> OpenVLA -> action -> LIBERO

---

## 2. LIBERO Input

The official OpenVLA LIBERO evaluation uses:

`obs["agentview_image"]`

The LIBERO environment is rendered at:

`256 x 256 x 3`

The image is not sent directly to the model.

Official preprocessing performs:

1. 180-degree image rotation using `img[::-1, ::-1]`
2. JPEG encode/decode matching the training data pipeline
3. Lanczos resizing to `224 x 224`
4. optional 0.9-area center crop for image-augmentation checkpoints

Human-upright visualization and OpenVLA training-compatible
preprocessing are therefore different.

---

## 3. Language Input

For standard OpenVLA, the prompt format is:

`In: What action should the robot take to <instruction>?`

followed by:

`Out:`

For LIBERO-Spatial Task 0:

`In: What action should the robot take to pick up the black bowl between the plate and the ramekin and place it on the plate?`

`Out:`

---

## 4. Model Input

The processor receives:

`processor(prompt, image)`

The processed multimodal inputs are passed to OpenVLA.

The official LIBERO path does not use robot proprioception as an
OpenVLA model input.

Conceptually:

`(RGB image, language instruction) -> OpenVLA`

---

## 5. Action Representation

LIBERO uses a 7-dimensional action:

`[dx, dy, dz, dRx, dRy, dRz, gripper]`

OpenVLA does not directly regress these seven continuous values.

Instead, each action dimension is represented as a discrete language-model
action token.

For a 7-D action, OpenVLA generates seven action tokens per control step.

---

## 6. Action Tokenization

OpenVLA uses uniform discretization over:

`[-1, 1]`

with:

- 256 bin edges
- 255 bin centers

Continuous normalized actions are clipped to `[-1, 1]`, digitized,
and mapped to tokens near the end of the language-model vocabulary.

Inference reverses this operation:

`token ID -> action-bin index -> normalized continuous action`

---

## 7. Action Normalization

OpenVLA training uses the `BOUNDS_Q99` scheme.

For each continuous action dimension:

`q01 = 1st percentile`

`q99 = 99th percentile`

Training normalization is:

`a_norm = clip(2 * (a - q01)/(q99 - q01 + eps) - 1, -1, 1)`

Inference unnormalization is:

`a = 0.5 * (a_norm + 1) * (q99 - q01) + q01`

The percentile statistics are dataset-specific.

For LIBERO evaluation, the task-suite name is used as the
unnormalization key, e.g.:

`libero_spatial`

---

## 8. Normalization Mask

For a standard 7-D EEF_POS action:

`[True, True, True, True, True, True, False]`

Therefore:

- dimensions 0-5 are percentile-normalized
- the gripper is not percentile-normalized

The gripper is treated as an absolute action.

---

## 9. Gripper Conversion

The training/data convention uses:

`0 = close`

`1 = open`

The official evaluation first converts:

`[0, 1] -> [-1, +1]`

and binarizes the value.

OpenVLA then flips the sign before execution because LIBERO expects:

`-1 = open`

`+1 = close`

This matches the empirically verified LIBERO action convention.

---

## 10. Complete Baseline Pipeline

The complete evaluation path is:

`LIBERO observation`

`-> agentview RGB`

`-> OpenVLA-compatible image preprocessing`

`-> language prompt`

`-> processor`

`-> OpenVLA autoregressive generation`

`-> 7 action tokens`

`-> normalized action values`

`-> dataset-specific unnormalization`

`-> gripper conversion`

`-> env.step(action)`

---

## 11. Local Numerical Reconstruction

A local diagnostic reproduced the OpenVLA action-processing pipeline
without loading the 7B model.

A synthetic physical action was:

`[0.02, -0.03, 0.01, 0.04, -0.02, 0.06, 1.0]`

After normalization, discretization, decoding, and reconstruction,
the continuous dimensions were recovered with small quantization errors.

This confirms that action tokenization introduces finite discretization
error that should be distinguished from meaningful causal action changes.

---

## 12. Thesis Policy Interface

A reusable policy abstraction was implemented:

`PolicyInput -> VLAPolicy -> PolicyOutput`

Baseline interface:

`pi(I, L) -> a`

Future reasoning-conditioned interface:

`pi(I, L, r) -> a`

The simulator therefore does not need to be rewritten when explicit
reasoning is introduced.

---

## 13. Physical Interface Validation

The mock baseline returned:

`[0.10, 0, 0, 0, 0, 0, -1]`

for ten simulator control steps.

Measured end-effector displacement:

`dx = +0.009896 m`

`dy = +0.000076 m`

`dz = -0.001786 m`

The dominant physical response was approximately +9.90 mm in X,
confirming the complete:

`policy -> action -> simulator`

interface.

---

## 14. Causal Research Connection

The baseline is:

`a = pi(I, L)`

The research architecture will introduce:

`r = g(I, L)`

and:

`a = pi(I, L, r)`

Causal intervention:

`r -> r'`

while preserving:

`I` and `L`

allows comparison of:

`a = pi(I, L, r)`

against:

`a' = pi(I, L, r')`

Potential measurements can occur at three levels:

1. action-token change
2. decoded continuous-action change
3. resulting physical trajectory change

This creates the causal chain:

`reasoning -> action tokens -> continuous action -> robot motion`

---

## 15. Compute Boundary

OpenVLA-7B inference was not executed locally.

The local RTX 3050 Laptop GPU has approximately 4 GB VRAM and is used for:

- LIBERO simulation
- preprocessing
- diagnostic scripts
- interface development
- causal experiment infrastructure

Full OpenVLA inference and parameter-efficient adaptation will require
a higher-memory remote GPU.
