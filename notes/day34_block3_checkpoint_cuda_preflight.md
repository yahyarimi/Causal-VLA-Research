# Day 34 Block 3 — Checkpoint and CUDA Preflight

**Experiment recorded:** 2026-10-22T19:37:21.911143+08:00

**Starting Git commit:** `968dc1a`

## Research Objective

Evaluate the structural plausibility of the local
SmolVLA checkpoint and CUDA compatibility of the
recorded LIBERO observation tensors.

The experiment was restricted to Safetensors
header inspection, static policy-source review,
configuration inspection, and a small CUDA probe.

## Local Checkpoint Inspection

Main checkpoint: `smolvla_libero/model.safetensors`

- File size: **1,218,047,032 bytes**
- Tensor entries: **788**
- BF16 tensors: **746**
- F32 tensors: **42**
- Header length: **114928 bytes**

All tensor offsets were within the file payload.
No overlapping byte ranges or recognized
shape/byte-size inconsistencies were detected.

The remaining four candidate Safetensors files
each contained four F32 tensor entries.

**No tensor payload was loaded or validated.**

These findings support metadata structural
consistency within the tested scope. They do
not establish model architecture compatibility
or checkpoint completeness.

## Local Configuration Inspection

The checkpoint directory contains:

- `config.json`
- `model.safetensors`
- `policy_preprocessor.json`
- `policy_postprocessor.json`
- Processor normalization weight files

Configuration JSON files parsed successfully.

However, neither the model configuration nor
the processor pipelines were executed.

## Policy Interface Inspection

Reviewed the installed `SmolVLAPolicy` source
and inspected batch-access patterns for:

- `prepare_images`
- `prepare_state`
- `predict_action_chunk`
- `select_action`
- `forward`

This static examination does not establish
the complete runtime policy input schema.

## Real LIBERO Observation and CUDA Results

The experiment reused a real recorded
LIBERO-Spatial TRAIN observation.

Verified CUDA tensor shapes:

- `observation.images.image`: `[1, 3, 256, 256]`
- `observation.images.image2`: `[1, 3, 256, 256]`
- `observation.state`: `[1, 8]`

CPU and CUDA observation values agreed in
the tested scope.

GPU: **NVIDIA GeForce RTX 3050 Laptop GPU**

- Free memory before probe:
  **3682 MiB**
- Free memory after probe:
  **3680 MiB**

Available memory and checkpoint size alone
cannot predict whether full SmolVLA inference
will fit on this GPU.

## Scientific Interpretation

Day 34 has now established:

1. SmolVLA source availability.
2. Successful isolated Python imports.
3. Presence of local candidate checkpoint files.
4. Structural consistency of inspected Safetensors headers.
5. Real observation tensor continuity on CUDA.

It has not established successful model
construction, checkpoint loading, processor
execution, or policy action generation.

No improved robotic task performance or
causal reasoning–action faithfulness was measured.

## Research Gates

- SmolVLA source availability: **VERIFIED**
- Offline policy imports: **VERIFIED**
- Local checkpoint file presence: **VERIFIED**
- Safetensors header structure: **TESTED**
- Real LIBERO CUDA observation continuity: **VERIFIED**
- Checkpoint architecture compatibility: **UNVERIFIED**
- Processor execution: **UNVERIFIED**
- Complete policy input schema: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Artifact Integrity

- Preflight experiment SHA-256:
  `197c01f30cccb859eed7c3def9d4ff344353402693a329133be8aea2b5c72ced`
- Original structured evidence SHA-256:
  `6c4805e369aa24f332ad7fa7142643870620bd7acd5ee5516a86d71d37608a5b`

## Next Research Activity

Day 34 Block 4 will consolidate the completed
research evidence, assess remaining checkpoint
and inference requirements, prepare the daily
research report and advisor progress summary,
and close the Git repository.

Future controlled inference feasibility experiments
must separately establish checkpoint compatibility,
valid preprocessing, and model execution before
making claims about generated robot actions.

Reasoning-adapter conditioning remains denied.
