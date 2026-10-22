# Day 27 Block 3 — Source-to-Tensor Continuity and GPU Safety

Starting Git commit: `81ed166`.

## Research Objective

Verify that observations read from the controlled LIBERO
HDF5 reader are converted consistently into diagnostic
SmolVLA-shaped tensors without inference-time label leakage.

## Implementation

- Implemented `libero_tensor_bridge.py`.
- Used actual local LIBERO-Spatial observations.
- Applied the previously documented Day 23 transforms.
- Produced two image tensors of shape `[1,3,256,256]`.
- Produced a robot-state tensor of shape `[1,8]`.
- Excluded task instructions, expert actions, and gold
  reasoning from the observation bridge.
- Added a verifier that independently re-reads the local
  dataset and reconstructs its expected observation tensors.

## Verified Experimental Results

- Local HDF5 source-to-tensor continuity passed.
- Fourteen continuity negative tests passed.
- Modified images and robot states were rejected.
- Invalid tensor structures and unexpected fields
  were rejected.
- A forged tensor bundle with a recomputed fingerprint
  was rejected by comparison with the local source.
- Four guarded adapter tests passed on the RTX 3050 GPU.
- Projection output remained exactly unchanged.
- Tested projection and adapter parameters remained unchanged.
- No unexpected forward hooks or gradients appeared.

## Scientific Interpretation

The experiment verifies reproducible source-to-tensor
continuity against the local dataset available during
the verification operation.

It does not authenticate the original LIBERO dataset,
prove physical capture time, or guarantee that the local
dataset cannot be changed or substituted by another process.

The tensor-bundle receipt and model input dictionaries are
not a general-purpose cryptographic identity mechanism.

The bridge deliberately does not provide a policy task
instruction. The GPU guard experiment used an explicitly
identified diagnostic task string whose runtime provenance
is not authenticated.

The guarded adapter tests do not verify global enforcement
over historical direct prototype injection paths.

Full pretrained SmolVLA inference was not performed.
No learned training or improvement in task performance
or causal reasoning-action faithfulness was demonstrated.

## Gate Decision

- Local source-to-tensor continuity: **VERIFIED**.
- Continuity negative tests: **14 PASSED**.
- GPU adapter-guard tests: **4 PASSED**.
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

- Bridge SHA-256: `25454f72edffed15983f035d1948bf3ba2d5542fc96321e98fde9b4b762ade20`.
- Test SHA-256: `0637db98bc04033bd8cc598f825cfd5ba80d4c96e839aae9c0505a806f2beaef`.
- Evidence SHA-256: `1d8be76d58c4b6633a2377d8c30be35f255922209609bb947a442fe0f07a6395`.

Block 4 will consolidate the final gate review, detailed
daily research report, and advisor-ready progress update.
