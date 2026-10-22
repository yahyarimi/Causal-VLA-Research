# Day 32 Block 3 — CUDA Instruction Acquisition Boundary Verification

**Experiment executed:** 2026-10-22T18:08:59.016195+08:00

**Starting Git commit:** `2f05f30`

## Research Objective

Evaluate the fail-closed instruction acquisition
contract alongside real LIBERO-Spatial observation
tensors on CUDA.

The experiment tests unsupported acquisition claims,
cross-session substitutions, temporal assertions,
instruction manipulation and adapter isolation.

## Experimental Environment

- GPU: **NVIDIA GeForce RTX 3050 Laptop GPU**
- Total GPU memory: **3770 MiB**
- Free GPU memory at start: **3682 MiB**
- Dataset: **LIBERO-Spatial**
- Split: **TRAIN**
- Episode: **demo_0**
- Timestep: **19**

The experiment reopened the local descriptor-bound
HDF5 observation source and converted its policy
observation tensors to CUDA.

## Source Continuity

- Instruction SHA-256:
  `0a91f8c396de41e282d3640365a14df8f0090791bbf2c2eb917423f4779752a9`
- Observation SHA-256:
  `662a1a56f025b46d3299dc1ec3867547004ba80bdf05252e269e8cdbcce65a19`
- Local binding SHA-256:
  `d193ac853f2946b32e81b70dc7098eb1c0d1562aa02c4be9cbad68ae3b61ebe8`
- Policy tensor SHA-256:
  `48051d6a37e4d6ed903064c58032157362c1ff978442b8eaf8179f3db37d4f70`

All fingerprints agreed with the previously
recorded local research evidence.

CPU-to-CUDA tensor values were preserved.

These checks establish local continuity only,
not independent dataset or instruction authenticity.

## Acquisition Contract Verification

**55 acquisition negative tests passed.**

The tested acquisition boundary rejected:

- Untrusted and cross-issuer identity claims.
- Untrusted and cross-session identity claims.
- Caller-selected public keys and signatures.
- Unsupported nonce assertions.
- Unsupported issue and expiry timestamps.
- Self-declared runtime authenticity.
- Self-declared freshness and replay protection.
- Offline gold reasoning data.
- Instruction substitutions and modifications.
- Cross-episode and altered-timestep claims.
- Modified instruction, observation and binding hashes.
- Invalid local records and acquisition claims.

Even a locally consistent instruction could not
obtain runtime authentication.

## CUDA Adapter Isolation

**19 CUDA adapter negative tests passed.**

The reviewed pathways included:

1. Central adapter authorization.
2. Historical direct injection.
3. Guarded inference injection.
4. Guarded temporal injection.

Three independent denial-fallback tests were
included within the 19 adapter tests.

The experiment recorded:

- Zero tested unauthorized hook-registration attempts.
- Unchanged CUDA projection output.
- Unchanged projection parameters.
- Unchanged adapter parameters.
- No unexpected forward hooks.
- No unexpected parameter gradients.

**Total Block 3 negative tests: 74 passed.**

## Scientific Interpretation

The results support fail-closed behavior for the
reviewed instruction-acquisition and adapter
interfaces under the tested conditions.

However, they do not demonstrate genuine
cryptographic instruction authentication.

The experiment did not independently verify an
instruction issuer or operate a trusted session
and persistent anti-replay cache.

Rejecting nonce and replay claims does not prove
that a functioning anti-replay mechanism exists.

The tests do not establish global PyTorch hook
enforcement or complete SmolVLA integration.

No task-success improvement or causal
reasoning-action faithfulness improvement
was measured.

## Research Gate Decision

- Local instruction consistency:
  **VERIFIED IN TESTED SCOPE**
- Acquisition negative tests: **55 PASSED**
- CUDA adapter negative tests: **19 PASSED**
- Total Block 3 negative tests: **74 PASSED**
- Independent issuer authentication: **UNVERIFIED**
- Independently managed trust anchor: **UNVERIFIED**
- Trusted session binding: **UNVERIFIED**
- Trusted instruction freshness: **UNVERIFIED**
- Trusted replay protection: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Full SmolVLA integration: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Artifact Integrity

- Experiment SHA-256: `b335d7a17bd3b4ac3f58e91f4ea3f47a5cefe779b30da5db99f0830d8ad2649f`
- Evidence SHA-256: `6a318741e70d47347a11a04dd0f77d993be2b8ef302a54964d81b4ebae2dbf8d`

## Next Research Activity

Day 32 Block 4 will consolidate the acquisition
audit, fail-closed acquisition contract, CUDA
negative-path verification, and final scientific
gate decisions.

The detailed daily research report and advisor
progress summary will be generated before
the final Day 32 GitHub closure.
