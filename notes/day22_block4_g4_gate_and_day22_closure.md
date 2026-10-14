# Day 22 Block 4 — G4 Gate and Day 22 Closure

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 15, 2026.

**Starting checkpoint:** `8844865`.

## G4 decision

**G4 — Native Training Loss: VERIFIED**

The promotion is intentionally narrow.

The genuine pretrained SmolVLA checkpoint executed its unmodified native
flow-matching training-loss path on a real leakage-safe TRAIN example.

The verified native loss was:

`0.45086414`

A real contextualized current-time prefix representation of shape
`[1, 149, 960]` was captured without modifying third-party SmolVLA
source.

The project-local five-field reasoning loss remained exactly:

`(q, e, rho, u, g)`

with gripper intention inside `u`.

The accepted gripper label was uncertain and therefore masked.

The verified combined objective was:

`L_total = L_native + lambda_reason * L_reason`

with:

- `L_native = 0.45086414`
- `L_reason = 1.96704161`
- `lambda_reason = 0.25`
- `L_total = 0.94262457`

Setting `lambda_reason=0` reproduced the genuine native SmolVLA loss
exactly.

## Scientific boundaries

This is **not** evidence of full adapter training.

No optimizer step occurred.

No pretrained SmolVLA parameter update occurred.

No learned-adapter training step occurred.

No policy action inference or simulator action was executed as part of
the G4 verification.

G5 parameter isolation is still UNVERIFIED.

G6 controls and metrics are still UNVERIFIED.

G7 compute and safety are still UNVERIFIED.

Training readiness remains FALSE.

## Final gate state

- G1 Field Semantics — VERIFIED
- G2 Ground-Truth Annotations — VERIFIED
- G3 Leakage-Safe Splits — VERIFIED
- G4 Native Training Loss — VERIFIED
- G5 Parameter Isolation — UNVERIFIED
- G6 Controls and Metrics — UNVERIFIED
- G7 Compute and Safety — UNVERIFIED

Day 22 is CLOSED.
