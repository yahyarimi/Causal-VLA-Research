# Day 20 Block 1 — Real Annotation Set Selection

**Scheduled research date:** October 5, 2026.

**Actual catch-up execution:** October 13, 2026.

**Starting checkpoint:** `56d04d3`.

## Purpose

Select a small, controlled and independently verified set of real
LIBERO transitions for the first candidate `(q,e,rho,u,g)` annotations.

No reasoning annotation is created in this block.

## Selection

- source pool: 30 verified Day 19 real transition packets;
- selected transitions: 10;
- represented tasks: 10/10;
- one selected transition per task;
- temporal coverage: 3 early, 4 middle, 3 late.

The 0.2/0.5/0.8 temporal fractions are sampling coverage only.
They are not semantic manipulation-stage labels.

## Annotation-generation evidence

Candidate annotation may use:

- task instruction as task-level context;
- current observation at t;
- recorded expert action at t;
- at most two preceding states from the same episode.

The next observation, reward and done values are reserved for
offline review and consistency checking.

They must not become current-time policy input.

## Gripper constraint

Gripper intention remains inside `u`.

There is no sixth reasoning field.

The raw action[6] `-1/+1` open-close sign convention remains
unverified and cannot be used to guess semantic gripper intention.

## Annotation state

Selected transitions: **10**.

Candidate annotations: **0**.

Accepted annotations: **0**.

## Gate state

G1 Field Semantics: **VERIFIED**.

G2-G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No model inference, training, or simulator rollout occurred.

## Selected packets

- `task00_demo_0_slot1_t0019` — coverage=0.2 — pick up the black bowl between the plate and the ramekin and place it on the plate
- `task01_demo_0_slot2_t0050` — coverage=0.5 — pick up the black bowl from table center and place it on the plate
- `task02_demo_0_slot3_t0120` — coverage=0.8 — pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate
- `task03_demo_0_slot1_t0024` — coverage=0.2 — pick up the black bowl next to the cookie box and place it on the plate
- `task04_demo_0_slot2_t0056` — coverage=0.5 — pick up the black bowl next to the plate and place it on the plate
- `task05_demo_0_slot3_t0120` — coverage=0.8 — pick up the black bowl next to the ramekin and place it on the plate
- `task06_demo_0_slot1_t0019` — coverage=0.2 — pick up the black bowl on the cookie box and place it on the plate
- `task07_demo_0_slot2_t0067` — coverage=0.5 — pick up the black bowl on the ramekin and place it on the plate
- `task08_demo_0_slot3_t0122` — coverage=0.8 — pick up the black bowl on the stove and place it on the plate
- `task09_demo_0_slot2_t0067` — coverage=0.5 — pick up the black bowl on the wooden cabinet and place it on the plate
