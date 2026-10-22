# Day 28 Block 3 — Bound-Source Tensor and GPU Safety

**Catch-up reporting date:** 2026-10-13

**Execution recorded at:** 2026-10-22T15:00:17.742009+08:00

**Starting commit:** `fb4621e`

The catch-up date is an administrative reporting label;
this experiment was not executed on October 13, 2026.

## Objective

Verify continuity between descriptor-bound LIBERO reads
and model-shaped observation tensors, while testing
fail-closed GPU adapter conditioning.

## Verified Results

- Used real LIBERO-Spatial TRAIN observations.
- Selected episode `demo_0`, timestep `19`.
- Produced two float32 RGB tensors `[1,3,256,256]`.
- Produced the eight-dimensional robot-state tensor.
- Preserved the previously documented preprocessing.
- Confirmed local descriptor-bound reread consistency.
- Confirmed local metadata fingerprint consistency.
- Passed seventeen tensor-continuity negative tests.
- Detected forged tensors with recomputed fingerprints
  when compared with the local source.
- Passed five adapter-guard tests on RTX 3050 CUDA.
- Verified unchanged projection outputs and parameters.
- Verified unchanged adapter parameters.
- Observed no unexpected forward hooks or gradients.

## Scientific Interpretation

These experiments provide evidence of consistency with
the local dataset opened during verification.

They do not establish that the original dataset was
independently authenticated, that the physical capture
time was verified, or that the source cannot be replaced
by a sufficiently privileged external process.

The HDF5 task metadata was not supplied as an authorized
runtime instruction. The GPU guard used only an explicitly
identified diagnostic instruction.

Expert actions, future observations and gold reasoning
were excluded from the observation bridge.

The guarded interface does not establish global enforcement
over historical direct prototype adapter hooks.

No full SmolVLA inference, native action-loss calculation,
optimizer step, or learned training occurred in this block.

## Gate Decision

- Descriptor-bound local tensor continuity: **VERIFIED**.
- Continuity negative tests: **17 PASSED**.
- GPU guard negative tests: **5 PASSED**.
- Tested parameter integrity: **VERIFIED**.
- Original dataset authenticity: **UNVERIFIED**.
- Physical capture time: **UNVERIFIED**.
- Runtime instruction provenance: **UNVERIFIED**.
- Non-oracle reasoning generator: **UNVERIFIED**.
- Global adapter integration: **UNVERIFIED**.
- Adapter conditioning: **DENIED**.
- G5/G6/G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.

## Artifact Integrity

- Bridge SHA-256: `1df180031fa05ef5358a3aaaeb18b5f6f81f77e7cc9dea53d25760eb4ef5bbd5`.
- Test SHA-256: `98c85ff45fd3b8a3c41c7c785b0de44f2dbecddfca74be1a6c1a851a4f512354`.
- Evidence SHA-256: `f54cd2316016c3e1e81cdaac70b0fda04154fb8de2036dd610a4a16518030f37`.

Block 4 will consolidate the Day 28 gate review and
prepare the October 13 catch-up report and progress summary.
