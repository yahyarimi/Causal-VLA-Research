# Day 22 Block 3 — Real SmolVLA Native + Reasoning Forward

**Scheduled research date:** October 7, 2026.

**Actual catch-up execution:** October 15, 2026.

**Starting checkpoint:** `65821c8`.

## Real source

Accepted TRAIN annotation:

`task00_demo_0_slot1_t0019`

The current observation at `t=19` and a complete 50-step expert
action chunk beginning at the same timestep were used.

No observation_(t+1), reward, or done signal was used.

## Native SmolVLA loss

The genuine pretrained checkpoint was loaded locally.

The unmodified native `SmolVLAPolicy.forward()` path was executed with
fixed flow-matching noise and time.

Native loss:

`0.45086414`

No native loss equation was replaced.

## Real prefix reasoning integration

The real contextualized prefix stream produced by the existing
`vlm_with_expert.forward()` call was captured project-side without
modifying third-party SmolVLA source.

A simple mean over prefix tokens was used only for this controlled
integration probe. No optimal pooling claim is made.

The auxiliary schema remains exactly:

`(q,e,rho,u,g)`

The gripper intention remains inside `u` and is masked because its
accepted label is uncertain.

## Combined objective

The tested contract is:

`L_total = L_native + lambda_reason * L_reason`

with `lambda_reason=0.25`.

Setting `lambda_reason=0` reproduced the genuine native loss exactly.

## Gradient boundary

One backward pass was executed through the project-local reasoning head
only.

The pretrained SmolVLA model was frozen and accumulated zero parameter
gradients.

No optimizer step or pretrained parameter update occurred.

No action inference or simulator action occurred.

## Gate state

G1-G3 remain VERIFIED.

G4 remains UNVERIFIED pending independent audit of this real-forward
evidence.

G5-G7 remain UNVERIFIED.

Training readiness remains FALSE.
