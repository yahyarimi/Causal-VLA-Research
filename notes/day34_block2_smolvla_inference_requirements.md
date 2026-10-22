# Day 34 Block 2 — SmolVLA Inference Requirements

**Audit recorded:** 2026-10-22T19:31:46.158870+08:00

**Starting Git commit:** `4e36552`

## Research Objective

Verify offline import compatibility and identify
local SmolVLA checkpoint candidates, policy
interfaces, and processor requirements.

No checkpoint loading or model inference was permitted.

## Local Environment

- LeRobot version: **0.6.1**
- Installation mode: **editable**
- Source root: `/home/abbayahayya/msc_thesis/third_party/lerobot/src/lerobot`

## Import Compatibility

**Four isolated offline import checks succeeded:**

1. `SmolVLAConfig`
2. `SmolVLAPolicy`
3. `SmolVLMWithExpertModel`
4. `make_smolvla_pre_post_processors`

Imports were tested in separate Python processes
with Hugging Face offline environment flags.

No policy was constructed or executed.

## Model Interface Findings

SmolVLA policy methods identified:

- `select_action`
- `predict_action_chunk`
- `forward`
- `prepare_images`
- `prepare_state`

The configuration exposes **39**
annotated fields.

Important settings include observation steps,
action-chunk size, state and action dimensions,
language-model identity and tokenizer length.

## Processor Requirements

Static source inspection identified:

- Observation renaming.
- Batch dimension handling.
- Task-text newline processing.
- Language tokenization.
- Device transfer.
- Input normalization.
- Action unnormalization.
- Output transfer to CPU.

The processor factory was successfully imported,
but no processor pipeline was constructed or executed.

The complete runtime observation schema
has not yet been validated.

## Candidate Local Checkpoints

Located the following candidate assets:

- `/home/abbayahayya/msc_thesis/checkpoints/smolvla_libero/model.safetensors`
- SmolVLA preprocessor normalization weights.
- SmolVLA postprocessor unnormalization weights.
- Separate CPU processor normalization weights.
- Separate CPU processor unnormalization weights.

**Five candidate weight files were confirmed present.**

The checkpoint tensors were not read or loaded.

File presence does not prove checkpoint integrity,
completeness, architecture compatibility,
or successful action generation.

## Scientific Interpretation

Day 34 Blocks 1 and 2 establish that local
SmolVLA source code exists, the identified symbols
are importable offline, and plausible local
model/processor weight files are present.

These are stronger prerequisites for a real
inference experiment than the prior synthetic
adapter-shape tests.

However, no complete SmolVLA input batch was
validated and no full policy forward pass
was executed.

The project has not yet demonstrated
non-oracle reasoning generation or improved
reasoning–action faithfulness.

## Gate Status

- SmolVLA source availability: **VERIFIED**
- Four offline imports: **VERIFIED**
- Candidate checkpoint file existence: **VERIFIED**
- Checkpoint compatibility: **UNVERIFIED**
- Processor execution: **UNVERIFIED**
- Full policy inference: **UNVERIFIED**
- Real policy observation schema: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal input availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Oracle-free inference data flow: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Artifact Integrity

- Audit script SHA-256:
  `9c2e9150c46fc4b7741b0f0d90f79808e5696f2c0b3ffe75134e26e06c89bced`
- Structured evidence SHA-256:
  `c30a380ed67187b3625de8eef04692ac1ab45ec7299f9ef8b7189e45795343e4`

## Day 34 Block 3 Direction

Investigate checkpoint configuration and
model-tensor compatibility before attempting
a controlled, unconditioned policy inference.

Any inference experiment must keep offline labels,
expert future actions and fabricated reasoning
tokens outside the policy's live reasoning inputs.

Existing reasoning-adapter authorization must
remain denied.
