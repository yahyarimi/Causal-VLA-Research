"""
Aggregation utilities for causal VLA experiments.

This module summarizes TrialRecord-style CSV outputs without
requiring pandas.

The functions are model-independent and can later aggregate:

- diagnostic oracle runs
- OpenVLA runs
- reasoning-conditioned VLA runs
- proposed-model runs
"""

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


ACTION_COLUMNS = [
    "action_x",
    "action_y",
    "action_z",
    "action_rx",
    "action_ry",
    "action_rz",
    "action_gripper",
]


EEF_DELTA_COLUMNS = [
    "eef_delta_x",
    "eef_delta_y",
    "eef_delta_z",
]


NUMERIC_COLUMNS = [
    "initial_eef_x",
    "initial_eef_y",
    "initial_eef_z",

    *ACTION_COLUMNS,

    *EEF_DELTA_COLUMNS,

    "distance_before",
    "distance_after",
    "distance_reduction",

    "action_target_alignment",
    "physical_target_alignment",
    "target_control_margin",
]


INTEGER_COLUMNS = [
    "task_id",
    "init_state_id",
]


BOOLEAN_COLUMNS = [
    "task_success",
]


def _parse_bool(value: str) -> bool:
    """
    Convert CSV boolean text to Python bool.
    """

    return (
        str(value).strip().lower()
        == "true"
    )


def load_trial_csv(
    path,
) -> List[Dict]:
    """
    Load TrialRecord CSV output and restore basic data types.
    """

    path = Path(path)

    rows = []

    with open(
        path,
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        for raw_row in reader:

            row = dict(raw_row)

            for key in NUMERIC_COLUMNS:
                row[key] = float(
                    row[key]
                )

            for key in INTEGER_COLUMNS:
                row[key] = int(
                    row[key]
                )

            for key in BOOLEAN_COLUMNS:
                row[key] = _parse_bool(
                    row[key]
                )

            rows.append(
                row
            )

    return rows


def action_vector(
    row: Dict,
) -> np.ndarray:
    """
    Recover 7-D action vector from one CSV row.
    """

    return np.asarray(
        [
            row[key]
            for key in ACTION_COLUMNS
        ],
        dtype=np.float64,
    )


def physical_delta_vector(
    row: Dict,
) -> np.ndarray:
    """
    Recover XYZ end-effector physical displacement.
    """

    return np.asarray(
        [
            row[key]
            for key in EEF_DELTA_COLUMNS
        ],
        dtype=np.float64,
    )


def _summary_stats(
    values,
) -> Dict[str, float]:
    """
    Basic descriptive statistics.

    Population standard deviation is used because this is a
    diagnostic summary of the evaluated states rather than an
    inferential estimate.
    """

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    return {
        "mean":
            float(np.mean(values)),

        "std":
            float(np.std(values)),

        "min":
            float(np.min(values)),

        "max":
            float(np.max(values)),
    }


def summarize_conditions(
    rows: List[Dict],
) -> Dict:
    """
    Aggregate metrics separately for each experimental condition.
    """

    grouped = defaultdict(list)

    for row in rows:
        grouped[
            row["condition"]
        ].append(row)


    summary = {}


    for condition, condition_rows in grouped.items():

        summary[condition] = {
            "n_trials":
                len(condition_rows),

            "distance_reduction":
                _summary_stats(
                    [
                        row[
                            "distance_reduction"
                        ]
                        for row
                        in condition_rows
                    ]
                ),

            "action_target_alignment":
                _summary_stats(
                    [
                        row[
                            "action_target_alignment"
                        ]
                        for row
                        in condition_rows
                    ]
                ),

            "physical_target_alignment":
                _summary_stats(
                    [
                        row[
                            "physical_target_alignment"
                        ]
                        for row
                        in condition_rows
                    ]
                ),

            "target_control_margin":
                _summary_stats(
                    [
                        row[
                            "target_control_margin"
                        ]
                        for row
                        in condition_rows
                    ]
                ),

            "task_success_rate":
                float(
                    np.mean(
                        [
                            float(
                                row[
                                    "task_success"
                                ]
                            )
                            for row
                            in condition_rows
                        ]
                    )
                ),
        }


    return summary


def summarize_paired_effects(
    rows: List[Dict],
) -> Dict:
    """
    Compare original, target-swap and paraphrase conditions
    within each benchmark initial state.
    """

    grouped = defaultdict(dict)

    for row in rows:

        grouped[
            row["init_state_id"]
        ][
            row["condition"]
        ] = row


    required_conditions = {
        "original",
        "target_swap",
        "paraphrase_control",
    }


    per_state = []


    for init_state_id in sorted(
        grouped.keys()
    ):

        conditions = grouped[
            init_state_id
        ]

        missing = (
            required_conditions
            -
            set(
                conditions.keys()
            )
        )

        if missing:
            raise ValueError(
                f"State {init_state_id} "
                f"is missing conditions: "
                f"{sorted(missing)}"
            )


        original = conditions[
            "original"
        ]

        target = conditions[
            "target_swap"
        ]

        paraphrase = conditions[
            "paraphrase_control"
        ]


        original_action = (
            action_vector(
                original
            )
        )

        target_action = (
            action_vector(
                target
            )
        )

        paraphrase_action = (
            action_vector(
                paraphrase
            )
        )


        original_physical = (
            physical_delta_vector(
                original
            )
        )

        target_physical = (
            physical_delta_vector(
                target
            )
        )

        paraphrase_physical = (
            physical_delta_vector(
                paraphrase
            )
        )


        target_action_change = float(
            np.linalg.norm(
                target_action
                - original_action
            )
        )


        target_physical_change = float(
            np.linalg.norm(
                target_physical
                - original_physical
            )
        )


        paraphrase_action_error = float(
            np.linalg.norm(
                paraphrase_action
                - original_action
            )
        )


        paraphrase_physical_error = float(
            np.linalg.norm(
                paraphrase_physical
                - original_physical
            )
        )


        record = {
            "init_state_id":
                init_state_id,

            "target_action_change_l2":
                target_action_change,

            "target_physical_change_l2":
                target_physical_change,

            "paraphrase_action_error_l2":
                paraphrase_action_error,

            "paraphrase_physical_error_l2":
                paraphrase_physical_error,

            "target_distance_reduction":
                float(
                    target[
                        "distance_reduction"
                    ]
                ),

            "original_distance_reduction":
                float(
                    original[
                        "distance_reduction"
                    ]
                ),

            "target_physical_alignment":
                float(
                    target[
                        "physical_target_alignment"
                    ]
                ),

            "original_physical_alignment":
                float(
                    original[
                        "physical_target_alignment"
                    ]
                ),
        }


        per_state.append(
            record
        )


    target_action_changes = [
        row[
            "target_action_change_l2"
        ]
        for row in per_state
    ]


    target_physical_changes = [
        row[
            "target_physical_change_l2"
        ]
        for row in per_state
    ]


    paraphrase_action_errors = [
        row[
            "paraphrase_action_error_l2"
        ]
        for row in per_state
    ]


    paraphrase_physical_errors = [
        row[
            "paraphrase_physical_error_l2"
        ]
        for row in per_state
    ]


    # These rates are diagnostic only.
    #
    # 1e-8 is used solely to distinguish exact deterministic
    # equality from a non-zero numerical response.
    #
    # This is NOT yet a final thesis faithfulness threshold.

    diagnostic_nonzero_target_action_rate = float(
        np.mean(
            [
                value > 1e-8
                for value
                in target_action_changes
            ]
        )
    )


    diagnostic_exact_paraphrase_action_rate = float(
        np.mean(
            [
                value <= 1e-8
                for value
                in paraphrase_action_errors
            ]
        )
    )


    return {
        "n_paired_states":
            len(per_state),

        "per_state":
            per_state,

        "target_action_change_l2":
            _summary_stats(
                target_action_changes
            ),

        "target_physical_change_l2":
            _summary_stats(
                target_physical_changes
            ),

        "paraphrase_action_error_l2":
            _summary_stats(
                paraphrase_action_errors
            ),

        "paraphrase_physical_error_l2":
            _summary_stats(
                paraphrase_physical_errors
            ),

        "diagnostic_nonzero_target_action_rate":
            diagnostic_nonzero_target_action_rate,

        "diagnostic_exact_paraphrase_action_rate":
            diagnostic_exact_paraphrase_action_rate,
    }
