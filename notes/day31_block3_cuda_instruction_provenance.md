# Day 31 Block 3 — CUDA Instruction Provenance Verification

**Experiment executed:** 2026-10-22T17:36:24.655013+08:00

**Starting Git commit:** `e788693`

## Research Objective

Evaluate the diagnostic instruction-provenance contract
alongside real LIBERO-Spatial observations on CUDA.

Verify rejection of unsupported instruction source claims,
instruction substitutions, forged temporal metadata, and
unauthorized adapter-conditioning requests.

## Experimental Environment

- GPU: **NVIDIA GeForce RTX 3050 Laptop GPU**
- GPU memory: **3770 MiB**
- Free memory at start: **3682 MiB**
- Dataset split: **TRAIN**
- Episode: **demo_0**
- Timestep: **19**

Real LIBERO observations were loaded through the local
descriptor-bound HDF5 source and converted into model-shaped
CUDA tensors.

The associated task instruction remained diagnostic-only.

## Research Evidence

- Instruction SHA-256:
  `0a91f8c396de41e282d3640365a14df8f0090791bbf2c2eb917423f4779752a9`
- Observation SHA-256:
  `662a1a56f025b46d3299dc1ec3867547004ba80bdf05252e269e8cdbcce65a19`
- Local binding SHA-256:
  `d193ac853f2946b32e81b70dc7098eb1c0d1562aa02c4be9cbad68ae3b61ebe8`
- Tensor SHA-256:
  `48051d6a37e4d6ed903064c58032157362c1ff978442b8eaf8179f3db37d4f70`

All four fingerprints were consistent with prior
locally recorded research evidence.

These hashes establish local continuity, not independent
authentication of the original dataset or task instruction.

## Provenance Verification Results

**27 provenance negative tests passed.**

The contract rejected:

- Caller-selected source classifications.
- Claims of offline, external, and runtime authority.
- Self-attested authentication and forged attestations.
- Offline gold reasoning labels.
- Substituted or modified instruction text.
- Incorrect instruction and observation fingerprints.
- Cross-episode identity substitutions.
- Stale, future, and malformed timestep claims.
- Invalid provenance records.

A locally consistent instruction still could not obtain
runtime authentication.

## Adapter Isolation Results

**17 CUDA adapter negative tests passed.**

These included three independent fail-closed fallback
checks across the reviewed adapter interfaces.

- Central authorization denied conditioning.
- Historical direct injection was rejected.
- Imported direct-injection alias was rejected.
- Inference and temporal guard requests were rejected.
- Substituted task instructions were rejected.
- Self-attested observation and task claims were rejected.
- Gold reasoning payloads were rejected.
- Zero tested forward-hook registration attempts.
- CUDA projection output unchanged.
- Projection and adapter parameters unchanged.
- No unexpected forward hooks or gradients.

**Total Block 3 negative tests: 44 passed.**

## Scientific Interpretation

The results provide evidence of local instruction
consistency and fail-closed behavior in the tested
provenance and adapter interfaces.

They do not demonstrate that an independent trusted
system issued the task instruction for the current
robot episode.

They also do not prove protection against arbitrary
PyTorch hook registration, runtime monkey-patching,
or unreviewed injection pathways.

No full SmolVLA model was loaded, no policy-performance
evaluation occurred, and no learned training was run.

## Research Gate Decision

- Local instruction consistency: **VERIFIED IN TESTED SCOPE**
- CUDA provenance negative tests: **27 PASSED**
- CUDA adapter negative tests: **17 PASSED**
- Independent fallback tests: **3 INCLUDED ABOVE**
- Original dataset authenticity: **UNVERIFIED**
- External instruction origin: **UNVERIFIED**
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

- Experiment SHA-256: `b3af6382d747cd2bb0d5ce8332a6130772d033992076156e41634c70c7ee562d`
- Evidence SHA-256: `e55bab60c99da78dea8efce086eec72f6f01cb3b963b7097b9c5735c3ff08f2f`

## Next Research Activity

Day 31 Block 4 will consolidate the source audit,
provenance contract, CUDA verification, and final
research gate decisions.

The daily research report and advisor progress summary
will be prepared before GitHub closure.
