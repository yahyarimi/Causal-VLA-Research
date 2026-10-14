# Day 21 Block 4 — G3 Leakage-Safe Split Readiness

**Scheduled research date:** October 6, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `2b6f92a`.

## Verified real split

The complete 500-episode LIBERO-Spatial dataset is partitioned using
whole demonstration episodes.

Episode counts:

- train: 400;
- validation: 50;
- test: 50.

Each of the 10 tasks contributes exactly:

- 40 train episodes;
- 5 validation episodes;
- 5 test episodes.

## Transition accounting

All 61,750 valid transitions inherit their source episode's split.

- train: 49,510;
- validation: 6,167;
- test: 6,073.

No transition or episode appears in more than one split.

## Determinism

The split is reproducible from the pinned procedure:

`SHA256(seed | global_episode_id)`

where the global episode identity is:

`<task_file>::<demo_N>`

## Leakage audit

Independent Block 3 verification found:

- episode overlap: 0;
- transition overlap: 0;
- missing episodes: 0;
- duplicate episodes: 0;
- unknown episodes: 0;
- unassigned transitions: 0;
- duplicate transition memberships: 0.

All 12 deliberate leakage/integrity corruptions were rejected.

## Accepted annotations

The 10 accepted Day 20 annotations inherit their complete source
episode's deterministic split:

- train: 8;
- validation: 1;
- test: 1.

No episode was moved to improve annotation distribution.

## G3 decision

**G3 — Leakage-Safe Splits: VERIFIED**

The verified scope is the deterministic real episode-level
train/validation/test split.

## Remaining gates

G1: VERIFIED.

G2: VERIFIED.

G3: VERIFIED.

G4-G7: UNVERIFIED.

Training readiness: FALSE.

No model inference, adapter training, or simulator rollout occurred.
