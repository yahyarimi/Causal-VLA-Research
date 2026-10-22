# MSc Thesis Advisor Progress Summary — Day 35

**Date:** 2026-10-22

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Research Focus

Investigated the compatibility of the local SmolVLA
checkpoint, tokenizer and preprocessing pathway with
recorded LIBERO-Spatial inputs, as preparation for
controlled policy-inference experiments.

## Completed Work

**Checkpoint architecture metadata:** Inspected
788 tensor entries representing approximately
604.9 million declared tensor elements.
Verified tensor descriptors and configuration
feature-shape agreement.

**Tokenizer and processor:** Identified local
SmolVLM tokenizer assets after the configured
offline model identifier failed to resolve.
Successfully loaded the tokenizer and executed
the SmolVLA CPU preprocessing pipeline on a
recorded LIBERO observation.

**Inference-input boundary:** Examined five
additional processor fields and confirmed that,
in the tested observation-only input, they contain
default values rather than future expert-action
or reward observations.

**Memory review:** Recorded approximately
10,869 MiB available system RAM and
the following GPU memory diagnostic:
`NVIDIA GeForce RTX 3050 Laptop GPU, 4096, 3760, 11`.

## Significant Results

- CPU processor construction and execution: **PASSED**
- Local task tokenization: **20 tokens**
- Camera observations: **two 256 × 256 RGB inputs**
- Robot-state input: **8 dimensions**
- Action feature declared by config: **7 dimensions**
- Checkpoint tensor-header inspection: **PASSED**

## Scientific Interpretation

The work strengthens evidence that the existing
local environment can prepare observations
for SmolVLA.

However, checkpoint-to-model compatibility,
full policy execution and real action generation
remain unverified.

No model training or improvement in
reasoning–action faithfulness was demonstrated.

## Next Research Priorities

Verify a strict inference-only input boundary,
trace extra-field provenance, compare checkpoint
tensor mappings to the model, and assess safe
memory-bounded model execution.

Proceed to unconditioned policy inference only
after those prerequisites are satisfied.

## Gate Status

- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generation: **UNVERIFIED**
- Live causal input authenticity: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**
