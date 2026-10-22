# Day 35 Block 2 — Offline SmolVLA Processor Validation

**Closure recorded:** 2026-10-22T20:41:42.328358+08:00

**Starting commit:** `5a84bcf`

## Objective

Validate local tokenizer availability, CPU processor
construction and actual preprocessing of a recorded
LIBERO-Spatial observation without executing SmolVLA.

## Initial Failure

The processor initially attempted to use the model
identifier `HuggingFaceTB/SmolVLM2-500M-Instruct`.

The required tokenizer was not present in the accessible
Hugging Face cache, so both tokenizer loading and
processor construction failed in offline mode.

## Local Asset Discovery

A bounded local asset search identified:

`/home/abbayahayya/msc_thesis/checkpoints/smolvlm_backbone_assets`

This directory contains tokenizer JSON, vocabulary,
merges and special-token metadata.

## Executed Diagnostics

All five local diagnostic checks passed:

1. Tokenizer metadata parsed.
2. The local tokenizer loaded and encoded task text.
3. The SmolVLA processor factory constructed CPU pipelines.
4. The recorded LIBERO observation passed continuity checks.
5. The processor produced a dictionary of prepared inputs.

Tokenizer class: **GPT2Tokenizer**

Vocabulary size: **49,280**

Task token count: **20**

## Prepared Tensor Shapes

| Tensor | Shape |
|---|---|
| First camera | `[1, 3, 256, 256]` |
| Second camera | `[1, 3, 256, 256]` |
| Robot state | `[1, 8]` |
| Language tokens | `[1, 20]` |
| Language attention mask | `[1, 20]` |

All reported output tensors remained on CPU.

## Unexpected/Additional Output Keys

The processor output also contained:

- `action`
- `info`
- `next.done`
- `next.reward`
- `next.truncated`

These keys were not supplied as actual expert future
actions or observed rewards in the diagnostic input.

**Their origin, values and possible influence on policy
inference were not established.**

A future experiment must inspect their creation and
confirm that training-only or placeholder fields cannot
introduce oracle information during action selection.

## Interpretation and Limitations

The local processor execution pathway has been demonstrated.

However, the local tokenizer's identity as the original
canonical tokenizer required by the checkpoint remains
**UNVERIFIED**.

The model configuration was changed in memory to use the
local tokenizer directory. The on-disk checkpoint config
was not intentionally modified.

No dataset normalization statistics were supplied to
the processor factory.

Complete SmolVLA inference input compatibility remains
**UNVERIFIED**.

The task instruction was a recorded diagnostic string,
not an independently authenticated live task command.

No SmolVLA model was instantiated.

No model weights were loaded.

No policy forward pass or robotic action generation occurred.

## Scientific Gate Decision

- Offline local tokenization: **VERIFIED IN TESTED SCOPE**
- CPU processor construction: **VERIFIED**
- CPU preprocessing execution: **VERIFIED**
- Recorded LIBERO tensor continuity: **VERIFIED**
- Canonical tokenizer identity: **UNVERIFIED**
- Extra processor-field provenance: **UNVERIFIED**
- Full policy input schema: **UNVERIFIED**
- Checkpoint load compatibility: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal input availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Research Artifacts

- `outputs/day35/02_processor_input_diagnostics.json`
- `outputs/day35/02b_tokenizer_assets.json`
- `outputs/day35/02c_local_tokenizer_processor.json`

Local tokenizer SHA-256:
`5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a`

## Next Research Direction

Block 3 should first inspect the origins of the additional
processor keys and the installed policy's use of prepared
inputs, then evaluate host/GPU memory feasibility and model
load compatibility.

Do not authorize conditioning or training because
preprocessing passed.
