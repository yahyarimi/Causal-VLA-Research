# MSc Thesis Advisor Progress Summary — Day 34

**Date:** 2026-10-22

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Research Focus

Investigated whether the local computational
environment contains the software, checkpoints
and input interfaces required for SmolVLA inference.

## Work Completed

Located the editable LeRobot installation
and identified 14 SmolVLA-related Python source files.

Confirmed successful isolated offline imports
of the model configuration, policy,
vision-language expert and processor factory.

Identified five candidate local checkpoint
and processor Safetensors files.

Inspected checkpoint headers and configuration
manifests without loading model weights.

Verified CPU-to-CUDA value preservation for
a real LIBERO-Spatial observation.

## Main Results

- **4/4 offline SmolVLA imports succeeded.**
- **5/5 Safetensors headers parsed successfully.**
- Main model header: **788 tensor entries**.
- Model dtype inventory:
  **746 BF16 and 42 F32 tensor entries**.
- Real LIBERO image/state tensors transferred
  to CUDA without changing tested values.

GPU: **NVIDIA GeForce RTX 3050 Laptop GPU**

## Scientific Interpretation

The experiments establish local source
availability, offline import compatibility,
candidate checkpoint presence and
limited Safetensors structural consistency.

They do not yet establish that the local
checkpoint loads successfully into this
SmolVLA implementation.

No policy inference or robot action
generation was performed.

No causal reasoning–action faithfulness
improvement was measured.

## Remaining Work

The next priority is to verify model
configuration compatibility, checkpoint
tensor mappings, processor dependencies
and the complete policy input schema.

GPU memory feasibility must be established
before attempting full model execution.

A non-oracle reasoning generator and
inference-time causal provenance remain
separate unresolved research requirements.

## Research Gate Status

- Checkpoint load compatibility: **UNVERIFIED**
- Processor execution: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal input availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Oracle-free runtime data flow: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**
