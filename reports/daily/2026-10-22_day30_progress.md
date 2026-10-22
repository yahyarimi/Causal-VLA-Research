# MSc Thesis Progress — Day 30

**Reporting date:** 2026-10-22

**Research:** Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Work Completed

Audited historical reasoning-adapter injection pathways.

Identified 15 historical direct-injection call sites
and implemented a centralized fail-closed authorization
boundary across three reviewed adapter interfaces.

## Experimental Results

- 18 CPU authorization tests passed.
- 23 CUDA authorization tests passed.
- Three fallback tests included in each test group.
- Real LIBERO observation-to-tensor consistency retained.
- No tested unauthorized CUDA hook-registration attempts.
- Tested projection and adapter parameters unchanged.

## Scientific Contribution

Established and evaluated a deny-by-default boundary
for reviewed reasoning-adapter injection interfaces.

The historical direct-injection entry point now rejects
unauthorized requests before forward-hook registration.

## Current Limitations

Global protection against arbitrary PyTorch hooks remains
unverified.

Trusted runtime task instructions, non-oracle reasoning
generation and full SmolVLA inference integration have
not been demonstrated.

No learned model training occurred.

## Next Research Priority

Advance trusted instruction provenance and full
inference-boundary verification while maintaining
the reviewed adapter authorization restrictions.

## Research Gates

- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
