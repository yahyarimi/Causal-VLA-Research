# Day 19 Block 2 — Five-Field Semantic Annotation Protocol

**Scheduled research date:** October 4, 2026.

**Actual catch-up execution:** October 10, 2026.

**Starting checkpoint:** `152ef9c`.

## Purpose

This block formalizes the candidate semantic annotation protocol
for the real LIBERO transition representation:

`(q, e, rho, u, g)`

No real transition is annotated or accepted in this block.

## q — Current Subtask / Stage

`q` answers:

> What broader manipulation stage is being executed now?

Canonical stages are:

- approach object
- align for grasp
- grasp object
- lift object
- transport object
- align for place
- place object
- release object
- retreat or stabilize
- uncertain

`q` describes the broader stage and must not simply duplicate `u`.

## e — Relevant Entity

`e` is the physical entity most directly relevant to the current
action intention.

Its identity must be grounded using task context and current
observation.

The task filename alone cannot establish `e`.

The manipulated object is not automatically `e` for every stage;
during goal-directed alignment, for example, the destination may
be the directly relevant entity.

## rho — Spatial / Interaction Relation

`rho` captures the task-relevant relation that helps explain the
current action.

It is represented internally as:

`(subject, relation, reference)`

inside the single field `rho`.

Allowed candidate relations include:

- separated
- near
- aligned for interaction
- contact
- held by gripper
- moving toward
- above/over target
- supported by
- at destination
- uncertain

Axis-specific relations such as left/right/front/behind are not
permitted until the relevant coordinate frame has been independently
verified.

A relation appearing in the task instruction must not be assumed to
remain true at every timestep.

## u — Immediate Action Intention

`u` answers:

> What immediate manipulation action is intended now?

It contains:

- arm intention
- gripper intention

The gripper intention therefore remains **inside `u`**.

There is no sixth reasoning field.

Possible gripper-intention values are:

- open
- close
- hold
- uncertain

However, raw action-channel sign cannot currently determine
open versus close because the `-1/+1` sign convention remains
unverified.

When evidence is insufficient, gripper intention must be marked
`uncertain`.

## g — Expected Resulting State

`g` is the expected near-term consequence if `u` succeeds.

Examples include:

- end effector closer to target
- end effector aligned with target
- object secured by gripper
- object lifted
- object closer to destination
- object aligned with destination
- object supported at destination
- object released
- stable task-completion state
- uncertain

`g` is an expectation formed from timestep `t`.

`observation_(t+1)` may be inspected offline to review whether the
expectation was reasonable, but it must not become current-time
policy input and must not simply be copied into `g`.

## Ambiguity Rule

If the available evidence does not uniquely support a field value,
that field must be marked `uncertain`.

The annotation protocol prefers uncertainty over fabricated
precision.

## Candidate Versus Ground Truth

Any future protocol-compliant annotation begins as a **candidate**.

Candidate status does not establish ground truth.

Acceptance requires the review procedure defined in later work.

## Current Readiness

Real candidate annotations created: **0**.

Real accepted annotations: **0**.

G1–G7 remain **UNVERIFIED**.

Training readiness remains **FALSE**.

No model inference, training, or simulator rollout occurred.
