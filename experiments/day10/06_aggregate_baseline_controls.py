"""
September 25 Catch-Up — Block 3

Aggregate and cross-check the Block 1 fixed-noise baseline
and Block 2 seeded closed-loop evaluation.

This script performs analysis only.
No model is loaded.
No simulator is launched.
"""

import csv
import json
from pathlib import Path

import numpy as np


HOME = Path.home()
PROJECT = HOME / "msc_thesis/project"
OUTPUT = PROJECT / "outputs/day10"

BLOCK1_PATH = (
    OUTPUT
    / "multistate_fixed_noise_baseline.json"
)

BLOCK2_PATH = (
    OUTPUT
    / "multistate_seeded_closed_loop.json"
)

REPORT_PATH = (
    OUTPUT
    / "aggregate_baseline_controls.json"
)

STATE_CSV_PATH = (
    OUTPUT
    / "aggregate_state_controls.csv"
)

SUMMARY_CSV_PATH = (
    OUTPUT
    / "aggregate_baseline_controls.csv"
)


# ============================================================
# Load previous verified outputs
# ============================================================

with open(
    BLOCK1_PATH,
    "r",
    encoding="utf-8",
) as f:
    block1 = json.load(f)


with open(
    BLOCK2_PATH,
    "r",
    encoding="utf-8",
) as f:
    block2 = json.load(f)


block1_records = {
    int(record["state_id"]): record
    for record in block1["records"]
}


block2_steps = block2["steps"]

block2_first_steps = {
    int(record["state_id"]): record
    for record in block2_steps
    if int(record["step_id"]) == 0
}


state_ids = sorted(
    block1_records.keys()
)


if state_ids != [0, 1, 2, 3, 4]:
    raise RuntimeError(
        f"Unexpected Block 1 states: {state_ids}"
    )


if sorted(
    block2_first_steps.keys()
) != state_ids:
    raise RuntimeError(
        "Block 2 first-step state set does not "
        "match Block 1."
    )


# ============================================================
# Cross-pipeline reproducibility
# ============================================================

state_rows = []

first_step_max_abs_differences = []
first_step_l2_differences = []

all_first_step_exact = True


for state_id in state_ids:

    offline_action = np.asarray(
        block1_records[
            state_id
        ][
            "A1_fixed_noise_action"
        ],
        dtype=np.float64,
    )


    live_action = np.asarray(
        block2_first_steps[
            state_id
        ][
            "raw_model_action"
        ],
        dtype=np.float64,
    )


    if (
        offline_action.shape != (7,)
        or live_action.shape != (7,)
    ):
        raise RuntimeError(
            f"Unexpected action shape "
            f"for state {state_id}."
        )


    difference = (
        live_action
        - offline_action
    )


    exact_equal = bool(
        np.array_equal(
            offline_action,
            live_action,
        )
    )


    max_abs_difference = float(
        np.max(
            np.abs(
                difference
            )
        )
    )


    l2_difference = float(
        np.linalg.norm(
            difference
        )
    )


    first_step_max_abs_differences.append(
        max_abs_difference
    )

    first_step_l2_differences.append(
        l2_difference
    )


    all_first_step_exact = (
        all_first_step_exact
        and exact_equal
    )


    block2_summary = next(
        summary
        for summary
        in block2[
            "state_summaries"
        ]
        if int(
            summary[
                "state_id"
            ]
        )
        == state_id
    )


    path_length = float(
        block2_summary[
            "trajectory_path_length_m"
        ]
    )


    net_displacement = float(
        block2_summary[
            "net_eef_displacement_m"
        ]
    )


    if path_length > 0.0:

        path_efficiency = (
            net_displacement
            / path_length
        )

    else:

        path_efficiency = float(
            "nan"
        )


    state_rows.append(
        {
            "state_id":
                state_id,

            "offline_first_action":
                offline_action.tolist(),

            "closed_loop_first_action":
                live_action.tolist(),

            "first_action_exact_equal":
                exact_equal,

            "first_action_l2_difference":
                l2_difference,

            "first_action_max_abs_difference":
                max_abs_difference,

            "trajectory_path_length_m":
                path_length,

            "net_eef_displacement_m":
                net_displacement,

            "path_efficiency":
                path_efficiency,

            "clipped_components":
                int(
                    block2_summary[
                        "total_clipped_action_components"
                    ]
                ),
        }
    )


# ============================================================
# Block 1 metrics
# ============================================================

b1 = block1["aggregate"]

noise_action_mean = float(
    b1[
        "sampling_noise_action_l2_mean"
    ]
)

noise_action_std = float(
    b1[
        "sampling_noise_action_l2_std"
    ]
)

cross_state_mean = float(
    b1[
        "fixed_noise_cross_state_action_l2_mean"
    ]
)

cross_state_std = float(
    b1[
        "fixed_noise_cross_state_action_l2_std"
    ]
)


if cross_state_mean <= 0.0:
    raise RuntimeError(
        "Cross-state mean must be positive."
    )


noise_to_state_ratio = (
    noise_action_mean
    / cross_state_mean
)


# ============================================================
# Block 2 metrics
# ============================================================

b2 = block2["aggregate"]

total_actions = int(
    b2[
        "total_learned_actions_executed"
    ]
)

total_clipped_components = int(
    b2[
        "total_clipped_action_components"
    ]
)


total_action_components = (
    total_actions * 7
)


component_clip_rate = (
    total_clipped_components
    / total_action_components
)


steps_with_clipping = sum(
    1
    for record in block2_steps
    if len(
        record[
            "clipped_indices"
        ]
    )
    > 0
)


step_clip_rate = (
    steps_with_clipping
    / total_actions
)


positive_motion_steps = sum(
    1
    for record in block2_steps
    if float(
        record[
            "eef_step_displacement_m"
        ]
    )
    > 0.0
)


positive_motion_rate = (
    positive_motion_steps
    / total_actions
)


path_efficiencies = np.asarray(
    [
        row[
            "path_efficiency"
        ]
        for row in state_rows
    ],
    dtype=np.float64,
)


# ============================================================
# Latency comparison
# ============================================================

offline_latency = float(
    b1[
        "inference_seconds_mean"
    ]
)

closed_loop_latency = float(
    b2[
        "mean_inference_seconds"
    ]
)


latency_difference = (
    closed_loop_latency
    - offline_latency
)


# ============================================================
# Consolidated aggregate
# ============================================================

aggregate = {
    "states":
        len(
            state_ids
        ),

    "offline_fixed_noise_repeat_pass_count":
        int(
            b1[
                "repeat_pass_count"
            ]
        ),

    "offline_fixed_noise_repeat_all_pass":
        bool(
            b1[
                "all_states_repeat_atol_1e7"
            ]
        ),

    "cross_pipeline_first_action_exact_count":
        int(
            sum(
                row[
                    "first_action_exact_equal"
                ]
                for row in state_rows
            )
        ),

    "cross_pipeline_first_action_all_exact":
        bool(
            all_first_step_exact
        ),

    "cross_pipeline_first_action_max_abs_difference":
        float(
            np.max(
                first_step_max_abs_differences
            )
        ),

    "cross_pipeline_first_action_l2_max":
        float(
            np.max(
                first_step_l2_differences
            )
        ),

    "sampling_noise_action_l2_mean":
        noise_action_mean,

    "sampling_noise_action_l2_std":
        noise_action_std,

    "fixed_noise_cross_state_action_l2_mean":
        cross_state_mean,

    "fixed_noise_cross_state_action_l2_std":
        cross_state_std,

    "sampling_noise_to_cross_state_mean_ratio":
        float(
            noise_to_state_ratio
        ),

    "closed_loop_actions":
        total_actions,

    "closed_loop_positive_motion_steps":
        positive_motion_steps,

    "closed_loop_positive_motion_rate":
        float(
            positive_motion_rate
        ),

    "clipped_action_components":
        total_clipped_components,

    "total_action_components":
        total_action_components,

    "component_clip_rate":
        float(
            component_clip_rate
        ),

    "steps_with_any_clipping":
        steps_with_clipping,

    "step_clip_rate":
        float(
            step_clip_rate
        ),

    "mean_path_efficiency":
        float(
            path_efficiencies.mean()
        ),

    "path_efficiency_std":
        float(
            path_efficiencies.std(
                ddof=0
            )
        ),

    "offline_inference_seconds_mean":
        offline_latency,

    "closed_loop_inference_seconds_mean":
        closed_loop_latency,

    "closed_loop_minus_offline_latency_seconds":
        float(
            latency_difference
        ),

    "corresponding_noise_consistency":
        bool(
            b2[
                "all_corresponding_noise_steps_consistent"
            ]
        ),

    "short_horizon_success_rate":
        float(
            b2[
                "task_success_rate"
            ]
        ),
}


# ============================================================
# Print report
# ============================================================

print("=" * 78)
print("SEPTEMBER 25 — BLOCK 3")
print("AGGREGATE BASELINE / CONTROL ANALYSIS")
print("=" * 78)


print(
    "\nFixed-noise repeat states:",
    aggregate[
        "offline_fixed_noise_repeat_pass_count"
    ],
    "/",
    aggregate[
        "states"
    ],
)


print(
    "Cross-pipeline exact first actions:",
    aggregate[
        "cross_pipeline_first_action_exact_count"
    ],
    "/",
    aggregate[
        "states"
    ],
)


print(
    "Maximum offline-vs-live "
    "first-action abs difference:",
    aggregate[
        "cross_pipeline_first_action_max_abs_difference"
    ],
)


print(
    "\nSampling-noise action L2 mean:",
    aggregate[
        "sampling_noise_action_l2_mean"
    ],
)


print(
    "Fixed-noise cross-state "
    "action L2 mean:",
    aggregate[
        "fixed_noise_cross_state_action_l2_mean"
    ],
)


print(
    "Noise/state mean ratio:",
    aggregate[
        "sampling_noise_to_cross_state_mean_ratio"
    ],
)


print(
    "\nClosed-loop learned actions:",
    aggregate[
        "closed_loop_actions"
    ],
)


print(
    "Steps with physical EEF motion:",
    aggregate[
        "closed_loop_positive_motion_steps"
    ],
    "/",
    aggregate[
        "closed_loop_actions"
    ],
)


print(
    "Clipped action components:",
    aggregate[
        "clipped_action_components"
    ],
    "/",
    aggregate[
        "total_action_components"
    ],
)


print(
    "Component clip rate:",
    aggregate[
        "component_clip_rate"
    ],
)


print(
    "Steps with any clipping:",
    aggregate[
        "steps_with_any_clipping"
    ],
    "/",
    aggregate[
        "closed_loop_actions"
    ],
)


print(
    "Step clip rate:",
    aggregate[
        "step_clip_rate"
    ],
)


print(
    "\nMean trajectory path efficiency:",
    aggregate[
        "mean_path_efficiency"
    ],
)


print(
    "Offline mean inference seconds:",
    aggregate[
        "offline_inference_seconds_mean"
    ],
)


print(
    "Closed-loop mean inference seconds:",
    aggregate[
        "closed_loop_inference_seconds_mean"
    ],
)


print(
    "Latency difference:",
    aggregate[
        "closed_loop_minus_offline_latency_seconds"
    ],
)


print(
    "\nCorresponding noise consistency:",
    aggregate[
        "corresponding_noise_consistency"
    ],
)


# ============================================================
# Save JSON
# ============================================================

report = {
    "calendar_date":
        "2026-09-25",

    "catch_up_execution_date":
        "2026-09-26",

    "block":
        3,

    "source_block1":
        str(
            BLOCK1_PATH
        ),

    "source_block2":
        str(
            BLOCK2_PATH
        ),

    "state_results":
        state_rows,

    "aggregate":
        aggregate,

    "causal_reasoning_test":
        False,

    "interpretation_scope":
        (
            "This analysis consolidates baseline "
            "reproducibility, stochastic-control, "
            "cross-pipeline consistency, and short-horizon "
            "closed-loop feasibility. It does not test "
            "causal reasoning faithfulness."
        ),
}


with open(
    REPORT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
    )


# ============================================================
# Per-state CSV
# ============================================================

with open(
    STATE_CSV_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.writer(f, lineterminator="\n")

    writer.writerow(
        [
            "state_id",
            "first_action_exact_equal",
            "first_action_l2_difference",
            "first_action_max_abs_difference",
            "trajectory_path_length_m",
            "net_eef_displacement_m",
            "path_efficiency",
            "clipped_components",
        ]
    )

    for row in state_rows:

        writer.writerow(
            [
                row[
                    "state_id"
                ],

                row[
                    "first_action_exact_equal"
                ],

                row[
                    "first_action_l2_difference"
                ],

                row[
                    "first_action_max_abs_difference"
                ],

                row[
                    "trajectory_path_length_m"
                ],

                row[
                    "net_eef_displacement_m"
                ],

                row[
                    "path_efficiency"
                ],

                row[
                    "clipped_components"
                ],
            ]
        )


# ============================================================
# Summary CSV
# ============================================================

with open(
    SUMMARY_CSV_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.writer(f, lineterminator="\n")

    writer.writerow(
        [
            "metric",
            "value",
        ]
    )

    for key, value in aggregate.items():

        writer.writerow(
            [
                key,
                value,
            ]
        )


print(
    "\nJSON report:",
    REPORT_PATH,
)

print(
    "State CSV:",
    STATE_CSV_PATH,
)

print(
    "Summary CSV:",
    SUMMARY_CSV_PATH,
)


required_pass = (
    aggregate[
        "offline_fixed_noise_repeat_all_pass"
    ]
    and
    aggregate[
        "cross_pipeline_first_action_all_exact"
    ]
    and
    aggregate[
        "corresponding_noise_consistency"
    ]
    and
    aggregate[
        "closed_loop_positive_motion_steps"
    ]
    ==
    aggregate[
        "closed_loop_actions"
    ]
)


if required_pass:

    print(
        "\nAGGREGATE BASELINE / "
        "CONTROL ANALYSIS: PASS"
    )

else:

    print(
        "\nAGGREGATE BASELINE / "
        "CONTROL ANALYSIS: "
        "REQUIRES INVESTIGATION"
    )
