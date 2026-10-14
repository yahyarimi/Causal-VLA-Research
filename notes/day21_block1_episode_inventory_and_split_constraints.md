# Day 21 Block 1 — Real Episode Inventory & Split Constraints

**Scheduled research date:** October 6, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `67644dc`.

## Purpose

Reconstruct the complete real LIBERO-Spatial episode inventory and define
the leakage rules that must be satisfied before creating a real
train/validation/test split.

No split is created in this block.

## Real-data inventory

Verified:

- task files: **10**;
- real demonstration episodes: **500**;
- timesteps: **62,250**;
- valid within-episode one-step transitions: **61,750**;
- terminal reward = 1: **500/500 episodes**;
- terminal done = 1: **500/500 episodes**;
- episodes per task: **50**.

## Episode identity

The global episode identifier is:

`<task_file>::<demo_N>`

This is required because identifiers such as `demo_0` are reused in
different task files.

Therefore `demo_N` alone cannot be used for cross-split overlap checking.

## Atomic split unit

The only permitted split unit is the **complete demonstration episode**.

If an episode is assigned to train, validation, or test, every valid
transition from that episode must remain in the same split.

For an episode of length `T`, valid transitions are:

`0 <= t < T-1`

Frame-level or transition-level random splitting is prohibited.

## Accepted Day 20 annotations

The 10 accepted Day 20 annotations were mapped back to their real source
episodes.

They originate from **10 unique episodes spanning all 10 tasks**.

Their future split membership must be inherited from their complete source
episode.

These episodes must not be moved simply to obtain a preferred annotation
distribution.

## Required Block 2 properties

The real split must:

- use complete episodes;
- be deterministic and reproducible;
- represent all 10 tasks;
- contain no episode overlap;
- contain no transition leakage;
- account for all 500 episodes exactly once;
- account for all 61,750 valid transitions exactly once.

## Current gate state

G1 Field Semantics: **VERIFIED**.

G2 Ground-Truth Annotations: **VERIFIED**.

G3 Leakage-Safe Splits: **UNVERIFIED**.

G4-G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No train/validation/test split has yet been created.

No model inference, training, or simulator rollout occurred.
