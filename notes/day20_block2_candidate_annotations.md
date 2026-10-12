# Day 20 Block 2 — First Real Five-Field Candidate Annotations

**Scheduled research date:** October 5, 2026.

**Actual catch-up execution:** October 13, 2026.

**Starting checkpoint:** `f74cd70`.

## Status

Ten real transitions now have protocol-compliant candidate
interpretations using exactly `(q,e,rho,u,g)`.

These records are **candidates only**.

Accepted ground-truth annotations remain **0**.

All gripper intentions are intentionally `uncertain` because the
raw action[6] `-1/+1` open-close sign convention remains unresolved.

One visually ambiguous transition is explicitly represented using
`uncertain` rather than forcing a stage/action interpretation.

## Candidate summary

### task00_demo_0_slot1_t0019

- q: `approach_object`
- e: `black_bowl`
- rho: `(end_effector, moving_toward, black_bowl)`
- u.arm_intention: `move_toward_object`
- u.gripper_intention: `uncertain`
- g: `end_effector_closer_to_target`
- status: `candidate_needs_independent_review`

### task01_demo_0_slot2_t0050

- q: `align_for_grasp`
- e: `black_bowl`
- rho: `(end_effector, near, black_bowl)`
- u.arm_intention: `align_with_object`
- u.gripper_intention: `uncertain`
- g: `end_effector_aligned_with_target`
- status: `candidate_needs_independent_review`

### task02_demo_0_slot3_t0120

- q: `align_for_place`
- e: `plate`
- rho: `(black_bowl, above_or_over_target, plate)`
- u.arm_intention: `align_with_destination`
- u.gripper_intention: `uncertain`
- g: `object_aligned_with_destination`
- status: `candidate_needs_independent_review`

### task03_demo_0_slot1_t0024

- q: `approach_object`
- e: `black_bowl`
- rho: `(end_effector, moving_toward, black_bowl)`
- u.arm_intention: `move_toward_object`
- u.gripper_intention: `uncertain`
- g: `end_effector_closer_to_target`
- status: `candidate_needs_independent_review`

### task04_demo_0_slot2_t0056

- q: `uncertain`
- e: `uncertain`
- rho: `(black_bowl, near, plate)`
- u.arm_intention: `uncertain`
- u.gripper_intention: `uncertain`
- g: `uncertain`
- status: `candidate_needs_independent_review`

### task05_demo_0_slot3_t0120

- q: `align_for_place`
- e: `plate`
- rho: `(black_bowl, above_or_over_target, plate)`
- u.arm_intention: `align_with_destination`
- u.gripper_intention: `uncertain`
- g: `object_aligned_with_destination`
- status: `candidate_needs_independent_review`

### task06_demo_0_slot1_t0019

- q: `approach_object`
- e: `black_bowl`
- rho: `(end_effector, moving_toward, black_bowl)`
- u.arm_intention: `move_toward_object`
- u.gripper_intention: `uncertain`
- g: `end_effector_closer_to_target`
- status: `candidate_needs_independent_review`

### task07_demo_0_slot2_t0067

- q: `align_for_grasp`
- e: `black_bowl`
- rho: `(end_effector, near, black_bowl)`
- u.arm_intention: `move_into_grasp_pose`
- u.gripper_intention: `uncertain`
- g: `end_effector_aligned_with_target`
- status: `candidate_needs_independent_review`

### task08_demo_0_slot3_t0122

- q: `align_for_place`
- e: `plate`
- rho: `(black_bowl, above_or_over_target, plate)`
- u.arm_intention: `align_with_destination`
- u.gripper_intention: `uncertain`
- g: `object_aligned_with_destination`
- status: `candidate_needs_independent_review`

### task09_demo_0_slot2_t0067

- q: `align_for_grasp`
- e: `black_bowl`
- rho: `(end_effector, near, black_bowl)`
- u.arm_intention: `move_into_grasp_pose`
- u.gripper_intention: `uncertain`
- g: `end_effector_aligned_with_target`
- status: `candidate_needs_independent_review`

## Readiness

G1 Field Semantics: **VERIFIED**.

G2 Ground-Truth Annotations: **UNVERIFIED pending independent review**.

G3-G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No model inference, adapter training, or simulator rollout occurred.
