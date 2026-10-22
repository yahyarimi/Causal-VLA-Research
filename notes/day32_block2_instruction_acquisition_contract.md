# Day 32 Block 2 — Instruction Acquisition Evidence Contract

**Experiment executed:** 2026-10-22T18:01:05.817686+08:00

**Starting Git commit:** `bc9d59b`

## Research Objective

Implement and verify a deny-by-default instruction
acquisition evidence contract for the LIBERO-based
Vision–Language–Action research pipeline.

The purpose is to distinguish local instruction consistency
from independently authenticated instruction acquisition.

## Research Context

Day 32 Block 1 audited 231 tracked Python files.

The selected source indicators did not establish an
independently managed instruction issuer, trust anchor,
authenticated runtime session, or trusted replay mechanism.

Therefore, the present experiment does not attempt
to claim successful cryptographic authentication.

## Implementation

Created:

`src/reasoning/instruction_acquisition_evidence.py`

The implementation provides:

- `InstructionAcquisitionClaim`
- `AcquisitionEvidenceDecision`
- `build_untrusted_local_acquisition_claim`
- `audit_untrusted_acquisition_claim`
- `require_authenticated_instruction_acquisition`

The acquisition contract reuses the Day 31 local
instruction-provenance consistency boundary.

It rejects caller-controlled assertions about:

- Issuer identity and session identity.
- Verification keys and cryptographic signatures.
- Nonces, issuance timestamps, and expiry timestamps.
- Claimed signature algorithms.
- Runtime authentication.
- Trusted freshness and replay protection.
- Offline gold reasoning content.

Valid local metadata can produce a diagnostic
consistency decision only.

The runtime instruction acquisition requirement
remains fail-closed.

## Real Dataset Verification

Dataset: LIBERO-Spatial, TRAIN split.

- Episode: `demo_0`
- Timestep: `19`
- Instruction SHA-256:
  `0a91f8c396de41e282d3640365a14df8f0090791bbf2c2eb917423f4779752a9`
- Observation SHA-256:
  `662a1a56f025b46d3299dc1ec3867547004ba80bdf05252e269e8cdbcce65a19`
- Local binding SHA-256:
  `d193ac853f2946b32e81b70dc7098eb1c0d1562aa02c4be9cbad68ae3b61ebe8`

The local fingerprints agree with the existing
Day 31 research evidence.

These fingerprints support local consistency only.
They do not independently authenticate the dataset,
instruction issuer, or runtime session.

## Experimental Results

**51 acquisition negative tests passed.**

The tests included:

- Untrusted issuer and session claims.
- Caller-supplied public keys and signatures.
- Unsupported nonces and time assertions.
- Unsupported freshness and replay assertions.
- Substituted instructions.
- Cross-episode and changed-timestep claims.
- Modified source fingerprints.
- Offline reasoning-label contamination.
- Invalid acquisition and local claim structures.
- Denial of runtime authentication for an otherwise
  locally consistent instruction.

**Four CPU adapter regression tests passed.**

The tested authorization pathways were:

1. Central adapter authorization.
2. Historical direct adapter injection.
3. Guarded inference adapter injection.
4. Guarded temporal adapter injection.

The tested projection and adapter parameters
remained unchanged.

No unauthorized forward-hook registration attempts
were observed in the tested interfaces.

**Total Block 2 negative tests: 55 passed.**

## Scientific Interpretation

The acquisition contract enforces rejection of
unsupported trust claims in the reviewed code paths.

This is not equivalent to a functioning trusted
runtime acquisition service.

In particular, the implementation does not:

- Verify externally issued cryptographic signatures.
- Maintain an independently managed trust-anchor store.
- Authenticate an external instruction issuer.
- Establish a trusted live robot session.
- Maintain a validated anti-replay state machine.
- Prove global adapter enforcement.
- Run full SmolVLA inference.
- Measure task success or reasoning-action faithfulness.

Rejection of caller-supplied replay assertions
must not be described as verified replay protection.

## Research Gate Decision

- Local diagnostic consistency: **VERIFIED IN TESTED SCOPE**
- Acquisition negative tests: **51 PASSED**
- CPU adapter regression tests: **4 PASSED**
- Total negative tests: **55 PASSED**
- Independent trust anchor: **UNVERIFIED**
- External issuer identity: **UNVERIFIED**
- Runtime session binding: **UNVERIFIED**
- Trusted freshness: **UNVERIFIED**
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

## Research Artifact Integrity

- Contract SHA-256: `c18fff39600a417d723927408674fd267b87d7131259d0443074d171ce1c460f`
- Experiment SHA-256: `d9f106d1dc99961183d6d32186e5c1510253c63fe2b870281216d283f8ec248d`
- Evidence SHA-256: `c0d2206b4d8247a1ef31090e90f3be41cb10c84ff1d6e3e3440fa03534e80c3f`

## Next Research Activity

Day 32 Block 3 will evaluate acquisition-claim
substitution, session and replay assertions,
and adapter isolation using real LIBERO observation
tensors on CUDA.

The CUDA tests will remain negative-path checks.
They will not claim cryptographic replay protection,
genuine runtime authentication, or training readiness.
