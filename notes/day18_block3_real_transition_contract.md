# Day 18 Block 3 — Real Transition Contract

**Scheduled research date:** October 3, 2026.

**Catch-up execution:** October 7, 2026.

**Starting checkpoint:** `d6c7e5f`.

## Verified transition inventory

The locally verified LIBERO-Spatial demonstrations contain:

- 10 task files;
- 500 real demonstration episodes;
- 62,250 recorded timesteps;
- 61,750 valid within-episode one-step transitions.

For an episode of length `T`, valid transition indices are:

`0 <= t < T-1`

Each transition therefore links:

`observation_t -> expert_action_t -> observation_(t+1)`

without crossing episode boundaries.

## Current-time observation

The verified current observation contains:

- agent-view RGB;
- eye-in-hand RGB;
- end-effector position;
- end-effector orientation;
- end-effector state;
- gripper state;
- joint state.

The task language instruction is stored at task-file level.

## Expert action

The recorded expert action is seven-dimensional.

Indices 0–5 correspond to the OSC pose-control portion.

Index 6 is the preserved final control channel consistent
with gripper control.

The exact `-1/+1` open/close sign convention remains
unverified and must not yet be assigned.

## Reasoning representation

The thesis representation remains exactly:

`(q, e, rho, u, g)`

where:

- `q`: current subtask/stage;
- `e`: target entity;
- `rho`: spatial relation;
- `u`: action intention, including gripper intention;
- `g`: expected resulting state.

Gripper intention is not a sixth reasoning field.

## Future-state leakage rule

`observation_(t+1)` may be used offline to supervise,
review, or evaluate the expected-state field `g`.

It must not be provided to the policy as part of the
current-time observation at timestep `t`.

## Current scientific limitation

The dataset now provides real expert trajectory evidence,
but no real five-field reasoning annotation has yet been
accepted.

G1–G7 therefore remain unverified.

No model inference, adapter training or simulator rollout
was performed during this contract construction.
