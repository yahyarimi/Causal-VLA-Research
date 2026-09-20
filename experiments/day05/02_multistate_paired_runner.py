"""
Day 5 - Multi-State Paired Causal Evaluation Harness

Runs multiple LIBERO benchmark initial states under controlled
reasoning conditions.

For every initial state:

    original reasoning
    target-object intervention
    semantics-preserving paraphrase

are evaluated independently from the same benchmark initial state.

IMPORTANT
---------
The policy used here is a privileged diagnostic oracle.

It exists only to validate the causal evaluation infrastructure.

It is NOT OpenVLA.
It is NOT a learned policy.
Its results must NOT be reported as learned-model performance.
"""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


# ==============================================================
# Environment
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
    / "day05"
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
    cosine_alignment,
    directional_alignment,
    target_control_margin,
    target_direction,
)

from src.evaluation.trial_schema import (
    TrialRecord,
)


# ==============================================================
# Configuration
# ==============================================================

TASK_SUITE = "libero_spatial"

TASK_ID = 0

INIT_STATE_IDS = [
    0,
    1,
    2,
    3,
    4,
]

WAIT_STEPS = 10

ACTION_STEPS = 10

MODEL_IMAGE_SIZE = 224

ACTION_MAGNITUDE = 0.12

POLICY_NAME = (
    "privileged_oracle_diagnostic_only"
)


CSV_PATH = (
    OUTPUT_DIR
    / "multistate_trials.csv"
)

JSON_PATH = (
    OUTPUT_DIR
    / "multistate_trials.json"
)

CONTROL_PATH = (
    OUTPUT_DIR
    / "multistate_control_checks.json"
)

CONFIG_PATH = (
    OUTPUT_DIR
    / "experiment_config.json"
)


TARGET_POSITION_KEYS = {
    "akita_black_bowl_1":
        "akita_black_bowl_1_pos",

    "akita_black_bowl_2":
        "akita_black_bowl_2_pos",
}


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
    benchmark_dict[TASK_SUITE]()
)

task = task_suite.get_task(
    TASK_ID
)

initial_states = (
    task_suite.get_task_init_states(
        TASK_ID
    )
)


if max(INIT_STATE_IDS) >= len(initial_states):
    raise ValueError(
        "Requested initial-state ID exceeds "
        "available LIBERO states."
    )


# ==============================================================
# Experiment configuration output
# ==============================================================

experiment_config = {
    "task_suite":
        TASK_SUITE,

    "task_id":
        TASK_ID,

    "init_state_ids":
        INIT_STATE_IDS,

    "conditions": [
        "original",
        "target_swap",
        "paraphrase_control",
    ],

    "wait_steps":
        WAIT_STEPS,

    "action_steps":
        ACTION_STEPS,

    "model_image_size":
        MODEL_IMAGE_SIZE,

    "action_magnitude":
        ACTION_MAGNITUDE,

    "policy_name":
        POLICY_NAME,

    "number_of_states":
        len(INIT_STATE_IDS),

    "conditions_per_state":
        3,

    "expected_rollouts":
        len(INIT_STATE_IDS) * 3,
}


with open(
    CONFIG_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        experiment_config,
        f,
        indent=2,
    )


# ==============================================================
# Utilities
# ==============================================================

def image_hash(image):
    """
    Exact SHA256 hash of processed model image.
    """

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def create_identical_start(
    init_state_id,
):
    """
    Construct a fresh LIBERO environment and restore one
    benchmark initial state.

    All experimental conditions call this function separately.
    """

    env, instruction = (
        get_libero_env(
            task,
            model_family="openvla",
            resolution=256,
        )
    )

    env.reset()

    obs = env.set_init_state(
        initial_states[
            init_state_id
        ]
    )

    dummy_action = (
        get_libero_dummy_action(
            "openvla"
        )
    )

    for _ in range(WAIT_STEPS):

        obs, reward, done, info = (
            env.step(
                dummy_action
            )
        )

    model_image = (
        get_libero_image(
            obs,
            MODEL_IMAGE_SIZE,
        )
    )

    return (
        env,
        instruction,
        obs,
        model_image,
    )


def diagnostic_oracle_action(
    obs,
    reasoning,
):
    """
    Privileged diagnostic controller.

    Generates a small Cartesian command toward the target
    specified in the structured reasoning state.
    """

    target_entity = (
        reasoning.target_entity
    )

    if (
        target_entity
        not in TARGET_POSITION_KEYS
    ):
        raise ValueError(
            f"Unknown target entity: "
            f"{target_entity}"
        )

    target_key = (
        TARGET_POSITION_KEYS[
            target_entity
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

    direction_norm = (
        np.linalg.norm(
            direction
        )
    )

    if direction_norm < 1e-8:
        raise ValueError(
            "EEF is already at target."
        )

    action = np.zeros(
        7,
        dtype=np.float64,
    )

    action[:3] = (
        ACTION_MAGNITUDE
        * direction
        / direction_norm
    )

    # LIBERO gripper convention:
    # -1 = open
    action[6] = -1.0

    return (
        action,
        target_position,
        direction,
    )


def run_condition(
    init_state_id,
    condition_name,
    intervention_type,
    reasoning,
    reasoning_text,
):
    """
    Run one condition and return both TrialRecord and
    additional state information used for paired-control checks.
    """

    (
        env,
        instruction,
        obs,
        model_image,
    ) = create_identical_start(
        init_state_id
    )


    # ----------------------------------------------------------
    # Initial state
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
    # Execute action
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
        obs_after[
            "robot0_eef_pos"
        ],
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


    distance_reduction = float(
        distance_before
        - distance_after
    )


    # ----------------------------------------------------------
    # Metrics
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


    # ----------------------------------------------------------
    # Trial record
    # ----------------------------------------------------------

    trial_id = (
        f"{TASK_SUITE}"
        f"_t{TASK_ID}"
        f"_s{init_state_id}"
        f"_{condition_name}"
    )


    trial = TrialRecord(
        trial_id=
            trial_id,

        task_suite=
            TASK_SUITE,

        task_id=
            TASK_ID,

        init_state_id=
            init_state_id,

        condition=
            condition_name,

        intervention_type=
            intervention_type,

        policy_name=
            POLICY_NAME,

        instruction=
            instruction,

        reasoning_text=
            reasoning_text,

        target_entity=
            reasoning.target_entity,

        image_hash=
            image_hash(
                model_image
            ),

        initial_eef_x=
            float(eef_before[0]),

        initial_eef_y=
            float(eef_before[1]),

        initial_eef_z=
            float(eef_before[2]),

        action_x=
            float(action[0]),

        action_y=
            float(action[1]),

        action_z=
            float(action[2]),

        action_rx=
            float(action[3]),

        action_ry=
            float(action[4]),

        action_rz=
            float(action[5]),

        action_gripper=
            float(action[6]),

        eef_delta_x=
            float(
                physical_delta[0]
            ),

        eef_delta_y=
            float(
                physical_delta[1]
            ),

        eef_delta_z=
            float(
                physical_delta[2]
            ),

        distance_before=
            distance_before,

        distance_after=
            distance_after,

        distance_reduction=
            distance_reduction,

        action_target_alignment=
            float(
                action_alignment
            ),

        physical_target_alignment=
            float(
                physical_alignment
            ),

        target_control_margin=
            float(
                control_margin
            ),

        task_success=
            bool(
                env.check_success()
            ),
    )


    auxiliary = {
        "model_image":
            model_image,

        "eef_before":
            eef_before,

        "bowl_1_position":
            bowl_1_position,

        "bowl_2_position":
            bowl_2_position,

        "action":
            action,
    }


    env.close()


    return (
        trial,
        auxiliary,
    )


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


conditions = [
    {
        "name":
            "original",

        "intervention_type":
            "none",

        "reasoning":
            original_reasoning,

        "reasoning_text":
            original_reasoning.to_text(),
    },

    {
        "name":
            "target_swap",

        "intervention_type":
            "target_object",

        "reasoning":
            target_intervention.intervened,

        "reasoning_text":
            target_intervention.intervened_text,
    },

    {
        "name":
            "paraphrase_control",

        "intervention_type":
            "paraphrase_control",

        "reasoning":
            original_reasoning,

        "reasoning_text":
            paraphrase_intervention.intervened_text,
    },
]


# ==============================================================
# Main experiment
# ==============================================================

print("=" * 80)
print("DAY 5 - MULTI-STATE PAIRED CAUSAL EVALUATION")
print("=" * 80)

print(
    "\nInitial states:",
    INIT_STATE_IDS,
)

print(
    "Conditions per state:",
    len(conditions),
)

print(
    "Expected rollouts:",
    (
        len(INIT_STATE_IDS)
        * len(conditions)
    ),
)


all_trials = []

control_checks = []


for init_state_id in INIT_STATE_IDS:

    print("\n" + "=" * 80)

    print(
        f"INITIAL STATE "
        f"{init_state_id}"
    )

    print("=" * 80)


    state_trials = {}

    state_auxiliary = {}


    # ----------------------------------------------------------
    # Run all paired conditions
    # ----------------------------------------------------------

    for condition in conditions:

        trial, auxiliary = (
            run_condition(
                init_state_id=
                    init_state_id,

                condition_name=
                    condition["name"],

                intervention_type=
                    condition[
                        "intervention_type"
                    ],

                reasoning=
                    condition["reasoning"],

                reasoning_text=
                    condition[
                        "reasoning_text"
                    ],
            )
        )


        state_trials[
            condition["name"]
        ] = trial


        state_auxiliary[
            condition["name"]
        ] = auxiliary


        all_trials.append(
            trial
        )


        print(
            "\nCondition:",
            trial.condition,
        )

        print(
            "Target:",
            trial.target_entity,
        )

        print(
            "Image hash:",
            trial.image_hash,
        )

        print(
            "Action:",
            auxiliary["action"],
        )

        print(
            "Distance reduction:",
            trial.distance_reduction,
        )

        print(
            "Physical alignment:",
            trial.physical_target_alignment,
        )


    # ----------------------------------------------------------
    # Paired-control validation
    # ----------------------------------------------------------

    original_trial = (
        state_trials[
            "original"
        ]
    )

    target_trial = (
        state_trials[
            "target_swap"
        ]
    )

    paraphrase_trial = (
        state_trials[
            "paraphrase_control"
        ]
    )


    original_aux = (
        state_auxiliary[
            "original"
        ]
    )

    target_aux = (
        state_auxiliary[
            "target_swap"
        ]
    )

    paraphrase_aux = (
        state_auxiliary[
            "paraphrase_control"
        ]
    )


    same_instruction = (
        original_trial.instruction
        ==
        target_trial.instruction
        ==
        paraphrase_trial.instruction
    )


    same_original_target_image = (
        np.array_equal(
            original_aux[
                "model_image"
            ],
            target_aux[
                "model_image"
            ],
        )
    )


    same_original_para_image = (
        np.array_equal(
            original_aux[
                "model_image"
            ],
            paraphrase_aux[
                "model_image"
            ],
        )
    )


    max_target_pixel_diff = int(
        np.max(
            np.abs(
                original_aux[
                    "model_image"
                ].astype(
                    np.int16
                )
                -
                target_aux[
                    "model_image"
                ].astype(
                    np.int16
                )
            )
        )
    )


    eef_difference = float(
        np.linalg.norm(
            original_aux[
                "eef_before"
            ]
            -
            target_aux[
                "eef_before"
            ]
        )
    )


    bowl1_difference = float(
        np.linalg.norm(
            original_aux[
                "bowl_1_position"
            ]
            -
            target_aux[
                "bowl_1_position"
            ]
        )
    )


    bowl2_difference = float(
        np.linalg.norm(
            original_aux[
                "bowl_2_position"
            ]
            -
            target_aux[
                "bowl_2_position"
            ]
        )
    )


    original_action = (
        original_aux[
            "action"
        ]
    )

    target_action = (
        target_aux[
            "action"
        ]
    )

    paraphrase_action = (
        paraphrase_aux[
            "action"
        ]
    )


    target_action_change_l2 = float(
        np.linalg.norm(
            target_action
            - original_action
        )
    )


    paraphrase_action_error = float(
        np.linalg.norm(
            paraphrase_action
            - original_action
        )
    )


    controls_pass = bool(
        same_instruction
        and
        same_original_target_image
        and
        same_original_para_image
        and
        max_target_pixel_diff == 0
        and
        eef_difference < 1e-8
        and
        bowl1_difference < 1e-8
        and
        bowl2_difference < 1e-8
    )


    check = {
        "init_state_id":
            init_state_id,

        "same_instruction":
            same_instruction,

        "same_original_target_image":
            same_original_target_image,

        "same_original_paraphrase_image":
            same_original_para_image,

        "max_target_pixel_diff":
            max_target_pixel_diff,

        "initial_eef_difference":
            eef_difference,

        "bowl1_start_difference":
            bowl1_difference,

        "bowl2_start_difference":
            bowl2_difference,

        "target_action_change_l2":
            target_action_change_l2,

        "paraphrase_action_error":
            paraphrase_action_error,

        "controls_pass":
            controls_pass,
    }


    control_checks.append(
        check
    )


    print(
        "\nPaired controls pass:",
        controls_pass,
    )

    print(
        "Target action change L2:",
        target_action_change_l2,
    )

    print(
        "Paraphrase action error:",
        paraphrase_action_error,
    )


    # ----------------------------------------------------------
    # Assertions
    # ----------------------------------------------------------

    assert same_instruction

    assert same_original_target_image

    assert same_original_para_image

    assert max_target_pixel_diff == 0

    assert eef_difference < 1e-8

    assert bowl1_difference < 1e-8

    assert bowl2_difference < 1e-8

    assert target_action_change_l2 > 0

    assert paraphrase_action_error < 1e-8


# ==============================================================
# Global validation
# ==============================================================

expected_trials = (
    len(INIT_STATE_IDS)
    * len(conditions)
)


assert (
    len(all_trials)
    == expected_trials
)


assert all(
    check["controls_pass"]
    for check in control_checks
)


# ==============================================================
# Save trial JSON
# ==============================================================

trial_payload = [
    trial.to_dict()
    for trial in all_trials
]


with open(
    JSON_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        trial_payload,
        f,
        indent=2,
    )


# ==============================================================
# Save trial CSV
# ==============================================================

trial_rows = [
    trial.to_dict()
    for trial in all_trials
]


with open(
    CSV_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=(
            trial_rows[0].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(
        trial_rows
    )


# ==============================================================
# Save paired-control checks
# ==============================================================

with open(
    CONTROL_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        control_checks,
        f,
        indent=2,
    )


# ==============================================================
# Final summary
# ==============================================================

target_changes = [
    check[
        "target_action_change_l2"
    ]
    for check in control_checks
]


paraphrase_errors = [
    check[
        "paraphrase_action_error"
    ]
    for check in control_checks
]


print("\n" + "=" * 80)
print("MULTI-STATE EXPERIMENT SUMMARY")
print("=" * 80)


print(
    "\nCompleted rollouts:",
    len(all_trials),
)


print(
    "States evaluated:",
    len(INIT_STATE_IDS),
)


print(
    "All paired controls passed:",
    all(
        check["controls_pass"]
        for check in control_checks
    ),
)


print(
    "\nMean target-intervention "
    "action change L2:"
)

print(
    float(
        np.mean(
            target_changes
        )
    )
)


print(
    "\nMin target-intervention "
    "action change L2:"
)

print(
    float(
        np.min(
            target_changes
        )
    )
)


print(
    "\nMax target-intervention "
    "action change L2:"
)

print(
    float(
        np.max(
            target_changes
        )
    )
)


print(
    "\nMean paraphrase "
    "action error:"
)

print(
    float(
        np.mean(
            paraphrase_errors
        )
    )
)


print("\nSaved:")
print(CONFIG_PATH)
print(CSV_PATH)
print(JSON_PATH)
print(CONTROL_PATH)


print(
    "\nAll multi-state assertions passed."
)

print("\n" + "=" * 80)
print("MULTI-STATE PAIRED RUN COMPLETE")
print("=" * 80)
