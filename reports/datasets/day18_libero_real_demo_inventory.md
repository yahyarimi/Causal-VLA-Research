# Day 18 Block 2 — Real LIBERO-Spatial Demonstration Inventory

**Scheduled research date:** October 3, 2026.

**Catch-up execution:** October 7, 2026.

**Starting checkpoint:** `4589164`.

## Acquisition provenance

Source repository:
`yifengzhu-hf/LIBERO-datasets`

Pinned revision:
`f13aa24a3da8c43c7225569f28c562979fa0e35a`

Downloaded suite:
`libero_spatial`

Files: **10 HDF5 files**

Total bytes: **6,237,050,764**

## Verified real data

Demonstration groups: **500**

Total aligned timesteps: **62,250**

Episodes per task file: **50**

Episode-length range: **75–197 timesteps**

Terminal `reward=1`: **500/500**

Terminal `done=1`: **500/500**

Dataset tag: `libero-v1`

Robot: Panda

Controller metadata: `OSC_POSE`

## Observations

Each audited timestep contains aligned:

- `agentview_rgb`
- `eye_in_hand_rgb`
- `ee_pos`
- `ee_ori`
- `ee_states`
- `gripper_states`
- `joint_states`

Actions are consistently shape `[T, 7]`.

The final action component has exactly two observed values:
`-1.0` and `+1.0`.

LIBERO's local action-reduction code preserves the first
three action components and the final action component when
reducing a longer action to four dimensions. Together with
the OSC pose configuration, this supports interpreting the
final component as the gripper/control channel.

The exact sign convention (`-1` versus `+1` as open/close)
has not yet been independently established and is therefore
left unresolved.

## Scientific status

Real LIBERO demonstration episodes are now locally available
and structurally verified.

This does **not** establish five-field reasoning labels.

Accepted real `(q,e,rho,u,g)` annotations: **0**.

No real leakage-safe train/validation/test partition has
yet been created.

No model inference, adapter training, or simulator rollout
was performed during the structural audit.

G1–G7 remain unverified.
