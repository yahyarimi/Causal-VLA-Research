# Day 35 Block 1 — SmolVLA Checkpoint Architecture Audit

**Experiment recorded:** 2026-10-22T20:25:46.066505+08:00

**Starting commit:** `1fcbaa5`

## Research Objective

Inspect the local SmolVLA checkpoint's tensor
names, shapes, dtypes and architecture indicators.

Compare them with the recorded model configuration
and real LIBERO observation feature declarations,
without loading model weights.

## Checkpoint Findings

- Main checkpoint: `/home/abbayahayya/msc_thesis/checkpoints/smolvla_libero/model.safetensors`
- Checkpoint size: **1,218,047,032 bytes**
- Header tensor entries: **788**
- Declared tensor elements: **604,934,176**
- BF16 tensor entries: **746**
- F32 tensor entries: **42**
- Declared payload size: **1,217,932,096 bytes**

The inspected header had no overlapping tensor
ranges or recognized shape/byte-size inconsistencies.

The header fingerprint matches the previously
recorded Day 34 evidence.

## Architecture Indicators

The checkpoint includes these projection weights:

| Parameter | Shape |
|---|---|
| `model.state_proj.weight` | `[960, 32]` |
| `model.action_in_proj.weight` | `[480, 32]` |
| `model.action_out_proj.weight` | `[32, 480]` |
| `model.action_time_mlp_in.weight` | `[480, 960]` |
| `model.action_time_mlp_out.weight` | `[480, 480]` |

The checkpoint also includes VLM and action-expert
parameter groups. Static name-pattern categories
may overlap and must not be added together as
independent component counts.

## Configuration and LIBERO Inputs

The local configuration declares:

- Policy type: `smolvla`
- Observation steps: `1`
- Action chunk size: `50`
- Number of action steps: `1`
- Action-sampling steps: `10`
- Maximum state dimension: `32`
- Maximum action dimension: `32`
- Actual input-state shape: `[8]`
- Output action shape: `[7]`
- Two image inputs, each `[3, 256, 256]`

The recorded LIBERO observation names and shapes
match these configuration declarations.

The actual 8-dimensional robot state must be
prepared appropriately for the 32-dimensional
state-projection input. Successful padding and
runtime feature mapping remain unverified.

## Scientific Interpretation

This experiment supports internal checkpoint
metadata consistency and declared input-shape
compatibility.

**It does not establish full checkpoint-to-model
architecture compatibility.**

The policy has not been constructed, and its
`state_dict` has not been compared with the
checkpoint's complete parameter mapping.

No checkpoint tensor payload was loaded.

No processor or policy forward execution occurred.

No robotic actions or non-oracle reasoning
predictions were generated.

## Gate Status

- Checkpoint header consistency: **TESTED**
- Tensor metadata inspection: **COMPLETED**
- Configuration and recorded feature-shape match: **TESTED**
- Model `state_dict` compatibility: **UNVERIFIED**
- Checkpoint loading: **NOT PERFORMED**
- Processor execution: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Oracle-free runtime data flow: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Artifact Integrity

- Audit script SHA-256: `d2abe74a72efba8c0322b662c6d465762fbc2101bd9340199ea5f865d5751545`
- Evidence SHA-256: `a044b5e86438b96590e7e16ba106d069c28952f0fb9b1b055d89ecd422c8a952`
- Checkpoint header SHA-256: `a29961e0eddb59562ae91632088caba2b15a07364e27b8bb64fefb0bd25b3b74`
- Configuration SHA-256: `e346a63094732ea28e05b08302a218306cf6541960b663a3cb4b6948e4efe6e0`
- Installed policy source SHA-256: `37b1d56f37510732a087cf5c32c05cd15d6234201a3f002f108ec4c53438cc7d`

## Next Research Activity

Day 35 Block 2 will investigate the actual
processor, tokenizer, configuration and
recorded LIBERO input-schema requirements.

The next stages should verify model compatibility
without prematurely attempting full CUDA inference
or authorizing reasoning-adapter conditioning.
