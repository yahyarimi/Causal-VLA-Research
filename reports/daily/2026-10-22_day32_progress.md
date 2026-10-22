# MSc Thesis Advisor Progress Summary — Day 32

**Reporting date:** 2026-10-22

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Research Objective

Investigate instruction-acquisition evidence and
strengthen the trust boundary for task instructions
in the LIBERO-based VLA pipeline.

## Work Completed

Audited 231 tracked
Python files and assessed instruction-source,
authentication, session and replay-related evidence.

Implemented a fail-closed instruction-acquisition
contract that reuses the existing local
instruction-provenance boundary.

The contract rejects unsupported issuer,
signature, session, nonce, freshness and
replay assertions.

It also rejects offline gold reasoning inputs.

## Experimental Results

- 51 CPU acquisition negative tests passed.
- 4 CPU adapter regression tests passed.
- 55 CUDA acquisition negative tests passed.
- 19 CUDA adapter negative tests passed.
- **129 total Day 32 negative tests passed.**

Real LIBERO TRAIN observations were transferred
to CUDA without changing their recorded values.

No tested unauthorized forward-hook registration
attempts occurred.

The tested projection and adapter parameters
remained unchanged.

## Research Significance

The new contract prevents untrusted caller-provided
instruction-acquisition assertions from being
mistaken for runtime authentication evidence
in the reviewed interfaces.

## Current Limitations

No external issuer or trust anchor has been
independently authenticated.

No persistent anti-replay cache was verified.

Runtime instruction authenticity remains unverified.

A validated non-oracle reasoning generator,
full SmolVLA integration and actual policy
performance evaluation remain outstanding.

The research has not yet demonstrated improved
causal reasoning–action faithfulness.

## Recommended Next Direction

Prioritize an executable non-oracle reasoning
source and full inference-path feasibility study,
while retaining the fail-closed acquisition and
adapter boundaries.

Investigate external authentication further only
where an actual trusted runtime instruction
source and relevant threat model exist.

## Research Gates

- Independent instruction origin: **UNVERIFIED**
- Trusted replay protection: **UNVERIFIED**
- Runtime instruction authentication: **UNVERIFIED**
- G5/G6/G7: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**
