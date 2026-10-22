# Day 31 Block 2 — Runtime Instruction Provenance Contract

**Experiment executed:** 2026-10-22T17:29:35.409885+08:00

**Starting commit:** `ab9b966`

## Research Objective

Develop a diagnostic-only provenance contract that checks
local LIBERO task instructions against their associated
observation records, episode identities, timesteps,
and source fingerprints.

The contract must not interpret local consistency as
independently authenticated runtime instruction origin.

## Implementation

Created:

`src/reasoning/runtime_instruction_provenance.py`

The module provides:

- `LocalInstructionProvenanceClaim`
- `InstructionProvenanceDecision`
- `build_local_diagnostic_claim`
- `audit_local_instruction_claim`
- `require_authenticated_runtime_instruction`

The contract classifies caller-supplied text,
local HDF5 metadata, offline approved annotations,
claims of external authentication, and claims of
current runtime instructions.

Only locally consistent HDF5 metadata can produce
a diagnostic consistency decision.

No source category can grant runtime authentication
or adapter-conditioning authorization.

## Real Dataset Verification

- Split: **TRAIN**
- Episode: **demo_0**
- Timestep: **19**
- Instruction SHA-256:
  `0a91f8c396de41e282d3640365a14df8f0090791bbf2c2eb917423f4779752a9`
- Observation SHA-256:
  `662a1a56f025b46d3299dc1ec3867547004ba80bdf05252e269e8cdbcce65a19`
- Local binding SHA-256:
  `d193ac853f2946b32e81b70dc7098eb1c0d1562aa02c4be9cbad68ae3b61ebe8`

All three fingerprints agree with Day 31 Block 1
research evidence.

## Experimental Results

- **34 instruction-provenance negative tests passed.**
- **3 adapter-authorization regression tests passed.**
- **37 total negative tests passed.**
- Substituted and modified instructions rejected.
- Episode and timestep substitutions rejected.
- Forged source and authentication assertions rejected.
- Unverified external attestations rejected.
- Offline gold reasoning labels rejected.
- Invalid records and malformed claims rejected.
- A locally valid instruction could not authorize
  runtime instruction use.
- No unauthorized hook-registration attempts.
- Tested projection output and parameters unchanged.

## Scientific Interpretation

The contract establishes consistency checks within
the tested local dataset and reviewed interfaces.

It does not authenticate who issued a task instruction,
whether that instruction was active at a physical robot
timestep, or whether an external source is trustworthy.

Caller-computed digests and locally matching instruction
text do not constitute independent source authentication.

Global PyTorch hook enforcement and full SmolVLA
integration remain outside the tested scope.

## Research Gate Decision

- Local instruction provenance contract:
  **VERIFIED WITHIN TESTED SCOPE**
- Independent dataset origin: **UNVERIFIED**
- External instruction origin: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Artifact Integrity

- Contract SHA-256: `8881d0cc6944e5db7315ea9f3edaa355f191a8bb2b0cea28420afcf27861729e`
- Test SHA-256: `f532fd0bcb21de8c7daee142e00f0945e320cb46b51086bbfd38e08a123d02cc`
- Evidence SHA-256: `8f45e9cb086fc6ef225cb84c0c40fe11aa37ab7f5ee5a395513c4990f3d1f358`

## Next Research Activity

Day 31 Block 3 will evaluate instruction substitution,
temporal mismatch, source-claim forgery and adapter
isolation using real LIBERO observation tensors on CUDA.

The new contract will remain diagnostic-only.
