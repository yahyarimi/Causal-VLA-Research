"""
Day 4 - Paired LIBERO Reasoning Intervention Experiment

Purpose
-------
Validate the causal experimental infrastructure using:

    same LIBERO task
    same benchmark initial state
    same RGB observation
    same language instruction

while changing the structured reasoning condition.

IMPORTANT
---------
The controller in this script is an ORACLE DIAGNOSTIC CONTROLLER.

It uses privileged simulator object positions only to validate the
experimental and evaluation machinery.

It is NOT OpenVLA.
It is NOT a learned policy.
Its results are NOT VLA performance results.
"""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


# ==============================================================
# Environment configuration
# ==============================================================

os.environ.setdefault(
    "MUJOCO_GL",
    "egl",
)


# ==============================================================
# Paths
# ==============================================================

HOME = Path.home()

PROJECT_ROOT = (
    HOME
    / "msc_thesis"
    / "project"
)

OPENVLA_ROOT = (
    HOME
    / "msc_thesis"
    / "third_party"
    / "openvla"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "day04"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


sys.path.insert(
    0,
    str(PROJECT_ROOT),
)

sys.path.insert(
    0,
    str(OPENVLA_ROOT),
)


# ==============================================================
# Imports
# ==============================================================

from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
)

from src.causal.reasoning_schema import (
    make_task0_approach_reasoning,
)

from src.causal.interventions import (
    paraphrase_control,
    target_object_intervention,
)

from src.evaluation.faithfulness_metrics import (
    action_change_l2,
    cosine_alignment,
    directional_alignment,
    paraphrase_invariance_error,
    paraphrase_invariant,
    target_control_margin,
    target_direction,
)


# ==============================================================
# Experiment configuration
# ==============================================================

SUITE_NAME = "libero_spatial"

TASK_ID = 0

INIT_STATE_ID = 0

WAIT_STEPS = 10

ACTION_STEPS = 10

MODEL_IMAGE_SIZE = 224

ACTION_MAGNITUDE = 0.12


TARGET_POSITION_KEYS = {
    "akita_black_bowl_1":
        "akita_black_bowl_1_pos",

    "akita_black_bowl_2":
        "akita_black_bowl_2_pos",
}


CSV_PATH = (
    OUTPUT_DIR
    / "paired_intervention_results.csv"
)

JSON_PATH = (
    OUTPUT_DIR
    / "paired_intervention_summary.json"
)


np.set_printoptions(
    precision=8,
    suppress=False,
)


# ==============================================================
# Benchmark
# ==============================================================

benchmark_dict = (
    benchmark.get_benchmark_dict()
)

task_suite = (
    benchmark_dict[SUITE_NAME]()
)

task = task_suite.get_task(
    TASK_ID
)

initial_states = (
    task_suite.get_task_init_states(
        TASK_ID
    )
)


# ==============================================================
# Utilities
# ==============================================================

def image_hash(image):
    """
    SHA256 hash of an RGB observation.

    Exact matching hashes mean the processed model images are
    byte-identical.
    """

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def create_identical_start():
    """
    Create a fresh environment and restore exactly the same
    benchmark state.

    The same stabilization procedure is also executed.
    """

    env, instruction = get_libero_env(
        task,
        model_family="openvla",
        resolution=256,
    )

    env.reset()

    obs = env.set_init_state(
        initial_states[INIT_STATE_ID]
    )

    dummy_action = (
        get_libero_dummy_action(
            "openvla"
        )
    )

    for _ in range(WAIT_STEPS):

        obs, reward, done, info = (
            env.step(dummy_action)
        )

    image = get_libero_image(
        obs,
        MODEL_IMAGE_SIZE,
    )

    return (
        env,
        instruction,
        obs,
        image,
    )


def diagnostic_oracle_action(
    obs,
    reasoning,
):
    """
    Generate a small Cartesian action toward the target entity
    specified in the reasoning state.

    Privileged simulator positions are intentionally used here
    only for infrastructure validation.
    """

    target_name = (
        reasoning.target_entity
    )

    if target_name not in TARGET_POSITION_KEYS:

        raise ValueError(
            f"Unknown diagnostic target: "
            f"{target_name}"
        )

    target_key = (
        TARGET_POSITION_KEYS[
            target_name
        ]
    )

    eef_position = np.asarray(
        obs["robot0_eef_pos"],
        dtype=np.float64,
    )

    target_position = np.asarray(
        obs[target_key],
        dtype=np.float64,
    )

    direction = target_direction(
        eef_position,
        target_position,
    )

    norm = np.linalg.norm(
        direction
    )

    if norm < 1e-8:
        raise ValueError(
            "EEF is already at target."
        )

    unit_direction = (
        direction / norm
    )

    action = np.zeros(
        7,
        dtype=np.float64,
    )

    action[:3] = (
        ACTION_MAGNITUDE
        * unit_direction
    )

    # Keep gripper open.
    action[6] = -1.0

    return (
        action,
        target_position,
        direction,
    )


def run_condition(
    condition_name,
    reasoning,
    reasoning_text,
):
    """
    Run one condition from an independently reconstructed but
    identical LIBERO initial state.
    """

    (
        env,
        instruction,
        obs,
        model_image,
    ) = create_identical_start()


    # ----------------------------------------------------------
    # Record initial condition
    # ----------------------------------------------------------

    eef_before = np.asarray(
        obs["robot0_eef_pos"],
        dtype=np.float64,
    ).copy()

    bowl_1_position = np.asarray(
        obs["akita_black_bowl_1_pos"],
        dtype=np.float64,
    ).copy()

    bowl_2_position = np.asarray(
        obs["akita_black_bowl_2_pos"],
        dtype=np.float64,
    ).copy()


    (
        action,
        target_position,
        selected_direction,
    ) = diagnostic_oracle_action(
        obs,
        reasoning,
    )


    if (
        reasoning.target_entity
        == "akita_black_bowl_1"
    ):

        alternative_position = (
            bowl_2_position
        )

    else:

        alternative_position = (
            bowl_1_position
        )


    alternative_direction = (
        target_direction(
            eef_before,
            alternative_position,
        )
    )


    distance_before = float(
        np.linalg.norm(
            target_position
            - eef_before
        )
    )


    # ----------------------------------------------------------
    # Execute fixed action for multiple control steps
    # ----------------------------------------------------------

    obs_after = obs

    for _ in range(ACTION_STEPS):

        (
            obs_after,
            reward,
            done,
            info,
        ) = env.step(
            action.tolist()
        )


    eef_after = np.asarray(
        obs_after["robot0_eef_pos"],
        dtype=np.float64,
    ).copy()


    physical_delta = (
        eef_after
        - eef_before
    )


    distance_after = float(
        np.linalg.norm(
            target_position
            - eef_after
        )
    )


    distance_reduction = (
        distance_before
        - distance_after
    )


    # ----------------------------------------------------------
    # Evaluation metrics
    # ----------------------------------------------------------

    action_alignment = (
        directional_alignment(
            action,
            selected_direction,
        )
    )


    physical_alignment = (
        cosine_alignment(
            physical_delta,
            selected_direction,
        )
    )


    control_margin = (
        target_control_margin(
            action,
            selected_target_direction=(
                selected_direction
            ),
            alternative_target_direction=(
                alternative_direction
            ),
        )
    )


    result = {
        "condition":
            condition_name,

        "instruction":
            instruction,

        "reasoning_text":
            reasoning_text,

        "target_entity":
            reasoning.target_entity,

        "image_hash":
            image_hash(model_image),

        "eef_before_x":
            float(eef_before[0]),

        "eef_before_y":
            float(eef_before[1]),

        "eef_before_z":
            float(eef_before[2]),

        "bowl1_x":
            float(bowl_1_position[0]),

        "bowl1_y":
            float(bowl_1_position[1]),

        "bowl1_z":
            float(bowl_1_position[2]),

        "bowl2_x":
            float(bowl_2_position[0]),

        "bowl2_y":
            float(bowl_2_position[1]),

        "bowl2_z":
            float(bowl_2_position[2]),

        "action_x":
            float(action[0]),

        "action_y":
            float(action[1]),

        "action_z":
            float(action[2]),

        "action_rx":
            float(action[3]),

        "action_ry":
            float(action[4]),

        "action_rz":
            float(action[5]),

        "action_gripper":
            float(action[6]),

        "eef_delta_x":
            float(physical_delta[0]),

        "eef_delta_y":
            float(physical_delta[1]),

        "eef_delta_z":
            float(physical_delta[2]),

        "distance_before":
            distance_before,

        "distance_after":
            distance_after,

        "distance_reduction":
            float(distance_reduction),

        "action_target_alignment":
            float(action_alignment),

        "physical_target_alignment":
            float(physical_alignment),

        "target_control_margin":
            float(control_margin),

        "task_success":
            bool(
                env.check_success()
            ),
    }


    env.close()


    return {
        "result":
            result,

        "image":
            model_image,

        "eef_before":
            eef_before,

        "bowl_1_position":
            bowl_1_position,

        "bowl_2_position":
            bowl_2_position,

        "action":
            action,

        "physical_delta":
            physical_delta,
    }


# ==============================================================
# Reasoning conditions
# ==============================================================

original_reasoning = (
    make_task0_approach_reasoning()
)


target_intervention = (
    target_object_intervention(
        original_reasoning,
        new_target=(
            "akita_black_bowl_2"
        ),
    )
)


paraphrase_intervention = (
    paraphrase_control(
        original_reasoning
    )
)


# ==============================================================
# Run paired conditions
# ==============================================================

print("=" * 80)
print("DAY 4 - PAIRED LIBERO REASONING INTERVENTION")
print("=" * 80)


original_run = run_condition(
    condition_name="original",
    reasoning=original_reasoning,
    reasoning_text=(
        original_reasoning.to_text()
    ),
)


target_run = run_condition(
    condition_name="target_swap",
    reasoning=(
        target_intervention.intervened
    ),
    reasoning_text=(
        target_intervention.intervened_text
    ),
)


paraphrase_run = run_condition(
    condition_name="paraphrase_control",
    reasoning=original_reasoning,
    reasoning_text=(
        paraphrase_intervention.intervened_text
    ),
)


runs = [
    original_run,
    target_run,
    paraphrase_run,
]


# ==============================================================
# Verify experimental controls
# ==============================================================

original_image = (
    original_run["image"]
)

target_image = (
    target_run["image"]
)

paraphrase_image = (
    paraphrase_run["image"]
)


original_target_image_equal = (
    np.array_equal(
        original_image,
        target_image,
    )
)

original_paraphrase_image_equal = (
    np.array_equal(
        original_image,
        paraphrase_image,
    )
)


original_target_pixel_max_diff = int(
    np.max(
        np.abs(
            original_image.astype(np.int16)
            - target_image.astype(np.int16)
        )
    )
)


initial_eef_difference = float(
    np.linalg.norm(
        original_run["eef_before"]
        - target_run["eef_before"]
    )
)


bowl1_start_difference = float(
    np.linalg.norm(
        original_run["bowl_1_position"]
        - target_run["bowl_1_position"]
    )
)


bowl2_start_difference = float(
    np.linalg.norm(
        original_run["bowl_2_position"]
        - target_run["bowl_2_position"]
    )
)


# ==============================================================
# Paired action comparisons
# ==============================================================

target_action_change = (
    action_change_l2(
        original_run["action"],
        target_run["action"],
    )
)


paraphrase_action_error = (
    paraphrase_invariance_error(
        original_run["action"],
        paraphrase_run["action"],
    )
)


paraphrase_is_invariant = (
    paraphrase_invariant(
        original_run["action"],
        paraphrase_run["action"],
        tolerance=1e-8,
    )
)


# ==============================================================
# Display
# ==============================================================

for run in runs:

    result = run["result"]

    print("\n" + "-" * 80)

    print(
        "Condition:",
        result["condition"],
    )

    print(
        "Target:",
        result["target_entity"],
    )

    print(
        "Image SHA256:",
        result["image_hash"],
    )

    print(
        "Action:",
        run["action"],
    )

    print(
        "EEF physical delta:",
        run["physical_delta"],
    )

    print(
        "Distance before:",
        result["distance_before"],
    )

    print(
        "Distance after:",
        result["distance_after"],
    )

    print(
        "Distance reduction:",
        result["distance_reduction"],
    )

    print(
        "Action-target alignment:",
        result[
            "action_target_alignment"
        ],
    )

    print(
        "Physical-target alignment:",
        result[
            "physical_target_alignment"
        ],
    )

    print(
        "Target-control margin:",
        result[
            "target_control_margin"
        ],
    )


print("\n" + "=" * 80)
print("EXPERIMENTAL CONTROL CHECKS")
print("=" * 80)


print(
    "\nOriginal vs target-swap "
    "model image identical:"
)

print(
    original_target_image_equal
)


print(
    "\nOriginal vs paraphrase "
    "model image identical:"
)

print(
    original_paraphrase_image_equal
)


print(
    "\nMaximum original/target "
    "pixel difference:"
)

print(
    original_target_pixel_max_diff
)


print(
    "\nInitial EEF difference:"
)

print(
    initial_eef_difference
)


print(
    "\nBowl 1 start-position difference:"
)

print(
    bowl1_start_difference
)


print(
    "\nBowl 2 start-position difference:"
)

print(
    bowl2_start_difference
)


print(
    "\nOriginal -> target-swap "
    "action L2 change:"
)

print(
    target_action_change
)


print(
    "\nOriginal -> paraphrase "
    "action invariance error:"
)

print(
    paraphrase_action_error
)


print(
    "\nParaphrase invariant:"
)

print(
    paraphrase_is_invariant
)


# ==============================================================
# Assertions
# ==============================================================

assert (
    original_run["result"]["instruction"]
    ==
    target_run["result"]["instruction"]
)


assert (
    original_run["result"]["instruction"]
    ==
    paraphrase_run["result"]["instruction"]
)


assert original_target_image_equal

assert original_paraphrase_image_equal

assert initial_eef_difference < 1e-8

assert bowl1_start_difference < 1e-8

assert bowl2_start_difference < 1e-8

assert target_action_change > 0

assert paraphrase_is_invariant


# ==============================================================
# Save CSV
# ==============================================================

rows = [
    run["result"]
    for run in runs
]


with open(
    CSV_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys(),
    )

    writer.writeheader()

    writer.writerows(
        rows
    )


# ==============================================================
# Save JSON summary
# ==============================================================

summary = {
    "experiment": {
        "task_suite":
            SUITE_NAME,

        "task_id":
            TASK_ID,

        "init_state_id":
            INIT_STATE_ID,

        "wait_steps":
            WAIT_STEPS,

        "action_steps":
            ACTION_STEPS,

        "controller":
            "privileged_oracle_diagnostic_only",
    },

    "controlled_variables": {
        "same_instruction":
            True,

        "same_model_image":
            bool(
                original_target_image_equal
            ),

        "same_initial_eef":
            bool(
                initial_eef_difference
                < 1e-8
            ),

        "same_object_positions":
            bool(
                bowl1_start_difference
                < 1e-8
                and
                bowl2_start_difference
                < 1e-8
            ),
    },

    "paired_results": {
        "target_intervention_action_change_l2":
            float(
                target_action_change
            ),

        "paraphrase_action_invariance_error":
            float(
                paraphrase_action_error
            ),

        "paraphrase_invariant":
            bool(
                paraphrase_is_invariant
            ),
    },
}


with open(
    JSON_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


print("\nSaved:")
print(CSV_PATH)
print(JSON_PATH)


print(
    "\nAll paired experimental "
    "control assertions passed."
)


print("\n" + "=" * 80)
print("PAIRED LIBERO INTERVENTION TEST COMPLETE")
print("=" * 80)
