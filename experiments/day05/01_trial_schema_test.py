"""
Day 5 - Trial Schema Validation
"""

import json
import sys
from pathlib import Path


PROJECT_ROOT = (
    Path.home()
    / "msc_thesis"
    / "project"
)

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)


from src.evaluation.trial_schema import (
    TrialRecord,
)


OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs/day05/trial_schema_example.json"
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)


trial = TrialRecord(
    trial_id="libero_spatial_t0_s0_original",

    task_suite="libero_spatial",

    task_id=0,

    init_state_id=0,

    condition="original",

    intervention_type="none",

    policy_name="diagnostic_oracle",

    instruction=(
        "pick up the black bowl between "
        "the plate and the ramekin and "
        "place it on the plate"
    ),

    reasoning_text=(
        "Subtask: approach_target. "
        "Target: akita_black_bowl_1."
    ),

    target_entity="akita_black_bowl_1",

    image_hash="example_hash",

    initial_eef_x=-0.211,

    initial_eef_y=-0.011,

    initial_eef_z=1.174,

    action_x=0.0468,

    action_y=0.0675,

    action_z=-0.0874,

    action_rx=0.0,

    action_ry=0.0,

    action_rz=0.0,

    action_gripper=-1.0,

    eef_delta_x=0.00488,

    eef_delta_y=0.00763,

    eef_delta_z=-0.01122,

    distance_before=0.3786,

    distance_after=0.3642,

    distance_reduction=0.0144,

    action_target_alignment=1.0,

    physical_target_alignment=0.9968,

    target_control_margin=0.0821,

    task_success=False,
)


payload = trial.to_dict()


print("=" * 80)
print("DAY 5 - TRIAL SCHEMA TEST")
print("=" * 80)


print("\nTrial ID:")
print(
    trial.trial_id
)


print("\nNumber of stored fields:")
print(
    len(payload)
)


print("\nSerialized trial:")
print(
    json.dumps(
        payload,
        indent=2,
    )
)


with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        payload,
        f,
        indent=2,
    )


# --------------------------------------------------------------
# Basic schema assertions
# --------------------------------------------------------------

assert (
    payload["task_suite"]
    == "libero_spatial"
)

assert (
    payload["task_id"]
    == 0
)

assert (
    payload["init_state_id"]
    == 0
)

assert (
    len(
        [
            payload["action_x"],
            payload["action_y"],
            payload["action_z"],
            payload["action_rx"],
            payload["action_ry"],
            payload["action_rz"],
            payload["action_gripper"],
        ]
    )
    == 7
)


print(
    "\nAll trial-schema assertions passed."
)

print("\nSaved:")
print(
    OUTPUT_PATH
)

print("\n" + "=" * 80)
print("TRIAL SCHEMA TEST COMPLETE")
print("=" * 80)
