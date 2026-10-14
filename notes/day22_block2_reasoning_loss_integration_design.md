# Day 22 Block 2 — Five-Field Reasoning-Loss Integration Design

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `1028668`.

## Native objective

The native SmolVLA action objective is preserved.

The verified native path is:

`actions -> flow target u_t -> predicted velocity v_t -> MSE`

The proposed reasoning objective must be additive:

`L_total = L_action_native + lambda_reason * L_reason`

The native action objective cannot be replaced.

Setting `lambda_reason = 0` is the native-compatibility mode.

No optimal value of `lambda_reason` is claimed in this block.

## Reasoning representation

The semantic schema remains exactly:

`(q,e,rho,u,g)`

`rho` remains one structured field internally represented by subject,
relation, and reference subheads.

`u` remains one structured field internally represented by arm intention
and gripper intention subheads.

No sixth gripper field is created.

## Uncertainty masking

`uncertain` is not trained as an ordinary semantic class.

Uncertain or absent labels use a masked target (`-100`) and contribute
zero auxiliary loss.

Because every accepted gripper intention is currently uncertain, the
gripper sub-loss has zero supervised examples and must remain inactive.

## Split boundary

Only the eight accepted annotations whose source episodes belong to the
training split may contribute reasoning supervision.

The one validation annotation and one test annotation are reserved for
evaluation and cannot contribute to training loss.

Open semantic vocabularies such as entity names are derived from
training labels only.

## Candidate feature source

The intended reasoning branch should use current-time prefix information
derived from images, robot state, and task language.

It must not consume observation_(t+1), future images, reward/done outcome
information, or validation/test targets.

The exact safety of using contextualized `prefix_out` still requires an
explicit attention-direction verification before implementation.

## Current status

This block defines the integration contract only.

No SmolVLA source has been modified.

No reasoning head has been implemented.

No numerical forward pass, loss computation, backward pass, optimizer
step, model inference, or simulator rollout occurred.

G1-G3 remain VERIFIED.

G4 remains UNVERIFIED.

G5-G7 remain UNVERIFIED.

Training readiness remains FALSE.
