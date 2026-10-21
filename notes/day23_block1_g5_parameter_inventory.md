# Day 23 — Block 1: G5 Parameter Inventory

Starting commit: `25f30c6`

## Verified research baseline

- Five semantic fields: `(q, e, rho, u, g)`
- Gripper intention remains inside `u`
- Eight internal reasoning prediction subheads
- Hidden dimension: 960
- Reasoning-head parameters: 47,089
- Trainable reasoning-head parameters: 47,089
- Frozen reasoning-head parameters: 0

## Existing architecture

The Day 22 G4 source contains explicit pretrained SmolVLA
parameter freezing and a verified real native-loss forward.

The reasoning head receives the genuine contextualized
SmolVLA prefix in the G4 experiment.

The existing learned state adapter is a separate prototype.
Its connection to the native action-loss computation graph
has not been established.

## Scientific limitations

This Block 1 audit did not load pretrained SmolVLA.
Therefore, its actual parameter count remains unverified.

The adapter parameter count and optimizer membership also
remain unverified.

G2 remains limited to the 10 approved reference annotations.
Uncertain gripper labels remain masked.
Episode-level splits must remain unchanged.

No pretrained parameter updates, optimizer steps, learned
training, or simulator actions occurred.

## Next research block

Day 23 Block 2 will investigate backbone parameter counts,
explicit freezing, parameter allowlisting, and optimizer
membership safeguards.

## Gate decision

**G5: UNVERIFIED**

**Training readiness: FALSE**
