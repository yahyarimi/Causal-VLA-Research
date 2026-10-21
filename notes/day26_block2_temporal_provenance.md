# Day 26 Block 2 — Temporal Provenance Protocol

Starting Git commit: `bcfbbf9`.

## Implementation

- Implemented a self-attested temporal consistency protocol.
- Associated input roles with episode and timestep claims.
- Added deterministic payload SHA-256 fingerprints.
- Checked camera images, robot state, and task instruction.
- Rejected inconsistent or unexpected input metadata.
- Kept inference-time adapter conditioning disabled.

## Verified results

- All 14 negative tests passed.
- Future and stale timestep claims were rejected.
- Cross-episode and incorrect-role claims were rejected.
- Tampered or altered payloads were detected when their
  supplied fingerprints were not updated.
- Unexpected future observations, expert actions, and
  gold reasoning inputs were rejected.
- Unauthorized reasoning IDs were rejected.

## Scientific limitations

The supplied metadata and fingerprints are self-attested.
A caller able to replace both the payload and its digest
can create another internally consistent claim.

Therefore, passing these checks does not authenticate
a real sensor, establish actual capture time, or prove
that observations genuinely came from the current timestep.

No validated non-oracle reasoning generator was connected.
No policy inference or genuine native action loss was run.

## Experiment scope

- Inputs: synthetic test tensors.
- GPU computation: not required.
- Gold annotations accessed: no.
- Expert future actions accessed: no.
- Model training: not performed.
- Optimizer steps: zero.

## Gate decision

- Declared temporal consistency: **VERIFIED**.
- Self-attested payload consistency: **VERIFIED**.
- Authenticated sensor provenance: **UNVERIFIED**.
- Actual timestep provenance: **UNVERIFIED**.
- Non-oracle reasoning generation: **UNVERIFIED**.
- Adapter conditioning: **DENIED**.
- G5: **UNVERIFIED**.
- G6: **UNVERIFIED**.
- G7: **UNVERIFIED**.
- Training readiness: **FALSE**.

## Evidence integrity

- Source SHA-256: `26efa522a67088ad2214ff862cbebad11788b434ee5e4c0077e2e49b433fd06c`.
- Test SHA-256: `d636afdf96751e40230fc048c490155bfb0f14f92dce625ee468852f2a226f0d`.
- Evidence SHA-256: `f56d76b52add5587646ddbb8be8e43b194af47638f1eaf6a9280aac1de4bc27c`.

Day 26 Block 3 will test GPU compatibility and
additional fail-closed temporal isolation.
