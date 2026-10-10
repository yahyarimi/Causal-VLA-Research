# Day 19 Block 1 — Real Annotation Evidence Audit

**Scheduled research date:** October 4, 2026.

**Actual catch-up execution:** October 10, 2026.

**Starting checkpoint:** `6e967bd`.

## Purpose

This block audits what real evidence is legitimately available
for constructing the five-field reasoning representation:

`(q, e, rho, u, g)`

It does not create or accept real reasoning labels.

## Verified real trajectory basis

- 10 LIBERO-Spatial task files
- 500 real demonstration episodes
- 62,250 recorded timesteps
- 61,750 valid within-episode transitions

## Evidence available at timestep t

Current-time evidence includes:

- task language instruction as task-level context;
- agent-view RGB;
- eye-in-hand RGB;
- end-effector position and orientation;
- end-effector state;
- gripper state;
- joint state.

The expert action at timestep `t` is available offline.

The next observation at `t+1` is available only as offline
supervision/review/evaluation evidence and must never be
exposed as current-time policy input.

## Five-field status

`q`: current subtask/stage.

`e`: currently relevant entity.

`rho`: spatial relation.

`u`: action intention, including gripper intention.

`g`: expected resulting state.

These meanings are retained from the prior contract, but their
operational annotation rules have not yet been G1-verified.

## Integrity constraints

Task filenames and language instructions are not timestep-level
expert reasoning labels.

BDDL task goals are not timestep-level reasoning labels.

Initialization states are not expert trajectories.

The final action component is consistent with gripper control,
but its `-1/+1` open-close sign convention remains unresolved.

Gripper intention remains inside `u`; no sixth field is allowed.

Future observation may support offline review of `g`, but cannot
become current-time policy input.

Candidate labels must not be promoted to accepted ground truth
without review.

## Readiness

Accepted real reasoning annotations: **0**.

G1–G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No model inference, training, or simulator rollout occurred in
this block.
