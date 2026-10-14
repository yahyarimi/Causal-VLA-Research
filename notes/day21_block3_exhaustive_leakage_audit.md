# Day 21 Block 3 — Exhaustive Leakage & Reproducibility Audit

**Scheduled research date:** October 6, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `43c2643`.

## Source reconstruction

The real LIBERO-Spatial HDF5 files were independently reconstructed:

- tasks: 10;
- episodes: 500;
- timesteps: 62,250;
- valid transitions: 61,750.

## Episode partition

The deterministic Block 2 split was regenerated independently using:

`SHA256(seed | global_episode_id)`

with pinned seed:

`day21-g3-libero-spatial-v1-20261006`

Verified episode counts:

- train: 400;
- validation: 50;
- test: 50.

Every task contains exactly:

- 40 train episodes;
- 5 validation episodes;
- 5 test episodes.

## Transition partition

Every valid transition identity was enumerated.

Verified:

- train transitions: 49,510;
- validation transitions: 6,167;
- test transitions: 6,073;
- total: 61,750.

Pairwise transition overlap is zero.

Pairwise episode overlap is zero.

No episode is fragmented.

## Accepted annotations

The 10 accepted Day 20 annotations inherit the deterministic split of
their complete source episodes:

- train: 8;
- validation: 1;
- test: 1.

No annotation-specific episode reassignment occurred.

## Negative integrity tests

Twelve deliberate corruption/leakage scenarios were injected and all
twelve were rejected.

These include:

- duplicate episode assignment;
- missing episode;
- unknown episode;
- episode reassignment;
- altered deterministic seed;
- transition overlap;
- episode fragmentation;
- frame-level splitting;
- transition-level splitting;
- accepted-annotation mapping corruption;
- premature G3 promotion;
- premature training readiness.

## Current gate state

G1: VERIFIED.

G2: VERIFIED.

G3: UNVERIFIED pending Block 4 promotion gate.

G4-G7: UNVERIFIED.

Training readiness: FALSE.

No model inference, adapter training, or simulator rollout occurred.
