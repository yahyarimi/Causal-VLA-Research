# Day 21 Block 2 — Deterministic Episode-Level Split

**Scheduled research date:** October 6, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `c7660aa`.

## Purpose

Create the first real LIBERO-Spatial train/validation/test split while
preserving complete demonstration episodes as indivisible units.

## Deterministic method

Global episode identity:

`<task_file>::<demo_N>`

Ranking key:

`SHA256(seed | global_episode_id)`

Pinned seed:

`day21-g3-libero-spatial-v1-20261006`

Episodes are ranked independently inside each task.

Each of the 10 tasks contains 50 episodes and is assigned:

- train: 40 episodes;
- validation: 5 episodes;
- test: 5 episodes.

This gives an exact episode-level 80/10/10 split per task.

## Global episode counts

- train: **400**
- validation: **50**
- test: **50**
- total: **500**

## Global timestep counts

- train: **49910**
- validation: **6217**
- test: **6123**
- total: **62,250**

## Global valid-transition counts

- train: **49510**
- validation: **6167**
- test: **6073**
- total: **61,750**

The timestep and transition proportions need not equal exactly
80/10/10 because complete episodes have different lengths.

## Leakage rules satisfied during construction

- each episode has one split assignment;
- train/validation/test episode sets are pairwise disjoint;
- all transitions inherit their source episode's split;
- no episode fragmentation occurs;
- no frame-level random split occurs;
- no transition-level random split occurs;
- all 500 episodes are assigned exactly once;
- all 61,750 valid transitions are accounted for exactly once.

Independent verification is still required before G3 can be promoted.

## Accepted Day 20 annotations

The 10 accepted annotations inherit the split of their complete source
episodes.

Distribution:

- train: **8**
- validation: **1**
- test: **1**

No episode was moved to obtain a preferred accepted-annotation
distribution.

## Gate state

G1: **VERIFIED**.

G2: **VERIFIED**.

G3: **UNVERIFIED pending independent verification**.

G4-G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No model inference, adapter training, or simulator rollout occurred.
