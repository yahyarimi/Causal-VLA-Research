# Day 35 Block 3 — SmolVLA Inference Boundary Audit

**Experiment time:** 2026-10-22T20:46:17.832808+08:00

**Starting commit:** `1f9e4e9`

## Research objective

Investigate additional processor outputs, inspect the installed
SmolVLA input-access methods, and assess available host/GPU
memory before attempting any model loading or inference.

## Observed processor inputs

The CPU experiment supplied only:

- `observation.images.image`
- `observation.images.image2`
- `observation.state`
- `task`

The task string came from a recorded LIBERO diagnostic
example, not an authenticated live robot task.

## Additional processor outputs

| Field | Observed value |
|---|---|
| `action` | `None` |
| `info` | `{}` |
| `next.done` | `False` |
| `next.reward` | `0.0` |
| `next.truncated` | `False` |

The original input did **not** contain these fields.
They appeared after CPU preprocessing.

In this tested case, no recorded expert future action,
task-success label or future reward value was supplied.

**Scientific qualification:** This does not establish the
creation point of each default or whether all inference
paths ignore these fields. Full runtime dataflow and
provenance remain unverified.

## Static policy inspection

Inspected the methods:

- `prepare_images`
- `prepare_state`
- `predict_action_chunk`
- `select_action`
- `forward`

The policy source accesses camera observations, state,
language tokens and attention masks through its methods.

The training-oriented `forward` method also references
the action input. This is not proof that `select_action`
consumes the same fields.

Before inference, establish the selected action-generation
call chain and construct an explicit policy input allowlist.

Static source inspection is not dynamic call tracing.

## Available computational memory

Host available memory:
**10869 MiB**

GPU memory measurement:
`NVIDIA GeForce RTX 3050 Laptop GPU, 4096, 3760, 11`

The local model checkpoint was previously measured
at approximately 1.13 GiB.

These figures do not verify that checkpoint construction,
loading, image processing, and model activations fit
within the GPU memory budget.

## Scientific gate decision

- CPU preprocessing execution: **VERIFIED**
- Tested extra-field default values: **VERIFIED**
- Extra-field source input absence: **VERIFIED**
- Full extra-field provenance: **UNVERIFIED**
- Policy use of extra fields: **UNVERIFIED**
- Full policy input schema: **UNVERIFIED**
- Canonical tokenizer identity: **UNVERIFIED**
- Model memory feasibility: **UNVERIFIED**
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

## Evidence fingerprints

- Original audit: `039f53618590ee10e183812eada5bff01a46ca724b6309ba4fd7e9cf60b0f4a9`
- Experimental evidence: `41cb46412a42e61a5929ae832cf7eb6242f69f43f6cb1b014005d5d02680d4da`
- Installed SmolVLA policy: `37b1d56f37510732a087cf5c32c05cd15d6234201a3f002f108ec4c53438cc7d`

## Next research steps

1. Define and test an inference-only feature allowlist.
2. Verify the actual `select_action` / `predict_action_chunk`
   data dependencies without using expert future actions.
3. Check checkpoint-to-architecture loading compatibility
   under a carefully bounded memory plan.
4. Preserve separate verification requirements for genuine
   non-oracle reasoning and adapter authorization.
