# Day 36 Block 1 — Inference-Only Input Boundary

**Experiment recorded:** 2026-10-22T21:11:13.721340+08:00

**Starting commit:** `71ca382`

## Research Objective

Build and execute a local, fail-closed inference-input
boundary using actual SmolVLA CPU preprocessing of a
recorded LIBERO-Spatial observation.

The goal is to prevent unapproved fields such as expert
future actions, gold reasoning and reward information
from entering this tested inference payload.

## Recorded Source

- Dataset: LIBERO-Spatial TRAIN
- Episode: `demo_0`
- Timestep: `19`
- Two RGB camera observations
- Eight-dimensional robot state
- Recorded task instruction

Record-to-tensor continuity was verified in the tested
scope. Independent live task authenticity was not verified.

## Task-Metadata Correction

The original instruction is a nonempty string before
preprocessing.

The SmolVLA processor returns the task metadata as a
list containing the task text with a trailing newline.

Two initial experimental attempts incorrectly assumed
the processed `task` field would remain a nonempty string
or an identical string.

The final boundary validates the source instruction
before processing and excludes raw task metadata
after tokenization.

This resolves the representation mismatch without
weakening tensor-shape, dtype or oracle-field restrictions.

## Accepted Inference Tensors

| Tensor | Shape | Dtype |
|---|---|---|
| First RGB image | `[1,3,256,256]` | float32 |
| Second RGB image | `[1,3,256,256]` | float32 |
| Robot state | `[1,8]` | float32 |
| Language tokens | `[1,20]` | int64 |
| Language attention mask | `[1,20]` | bool |

The tested boundary retained exactly these five
tensors, preserved their values and excluded the
raw task metadata and processor default fields.

## Negative Tests

All ten negative tests passed by rejecting:

1. Gold-reasoning injection.
2. Future expert-action injection.
3. Populated action field.
4. Populated reward field.
5. Populated done field.
6. Missing robot state.
7. Invalid robot-state shape.
8. Invalid language-token dtype.
9. Nonfinite camera pixel.
10. Invalid attention-mask shape.

These are **ten local negative-test executions**,
not evidence of globally enforced restrictions.

## Action-Selection Interfaces

Static AST review identified these SmolVLA methods:

- `select_action`
- `predict_action_chunk`
- `prepare_images`
- `prepare_state`
- `forward`

The action-selection methods reference `_prepare_batch`
and `_get_action_chunk`.

A follow-up experiment must inspect their actual
input expectations and dataflow, including any image
padding masks and internal state/action transformations.

Static inspection does not establish runtime compatibility.

## Scientific Interpretation

This experiment verified one local CPU inference-input
allowlist using an actual processed LIBERO observation.

No SmolVLA policy was constructed.
No checkpoint tensor payload was loaded.
No full model inference was executed.
No robotic actions were generated.

## Scientific Gate Decision

- Real observation continuity: **VERIFIED IN TEST**
- CPU preprocessing: **EXECUTED**
- Five-tensor local allowlist: **VERIFIED IN TEST**
- Ten adversarial negative tests: **PASSED**
- Global policy input enforcement: **UNVERIFIED**
- Canonical tokenizer identity: **UNVERIFIED**
- Complete policy input schema: **UNVERIFIED**
- Checkpoint architecture compatibility: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Oracle-free runtime dataflow: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Evidence Integrity

- Experiment SHA-256: `11c99ecae125764d47afe23050abc9dccce201083eefdc1683e1e3c2bfd318a0`
- Evidence SHA-256: `9689ef33e053008328e130cec0aa42a61962d2412df9ae312d155e1ee6f44356`

## Next Research Activity

Day 36 Block 2 should inspect the actual SmolVLA
model construction and checkpoint-loading requirements,
including the action-selection call chain.

Attempt unconditioned model inference only after
the architecture and memory requirements permit it.

Reasoning-adapter conditioning remains denied.
