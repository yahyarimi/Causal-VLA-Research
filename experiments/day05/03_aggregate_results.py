"""
Day 5 - Aggregate Multi-State Causal Evaluation Results
"""

import json
import sys
from collections import Counter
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


from src.evaluation.experiment_aggregation import (
    load_trial_csv,
    summarize_conditions,
    summarize_paired_effects,
)


INPUT_CSV = (
    PROJECT_ROOT
    / "outputs/day05/multistate_trials.csv"
)

CONTROL_JSON = (
    PROJECT_ROOT
    / "outputs/day05/multistate_control_checks.json"
)

OUTPUT_JSON = (
    PROJECT_ROOT
    / "outputs/day05/experiment_summary.json"
)


print("=" * 80)
print("DAY 5 - MULTI-STATE RESULT AGGREGATION")
print("=" * 80)


# ==============================================================
# Load
# ==============================================================

rows = load_trial_csv(
    INPUT_CSV
)


with open(
    CONTROL_JSON,
    "r",
    encoding="utf-8",
) as f:

    control_checks = (
        json.load(f)
    )


print("\nNumber of trial rows:")
print(
    len(rows)
)


condition_counts = Counter(
    row["condition"]
    for row in rows
)


print("\nCondition counts:")

for condition in sorted(
    condition_counts
):

    print(
        f"  {condition}: "
        f"{condition_counts[condition]}"
    )


state_ids = sorted(
    set(
        row["init_state_id"]
        for row in rows
    )
)


print("\nInitial states:")
print(
    state_ids
)


policy_names = sorted(
    set(
        row["policy_name"]
        for row in rows
    )
)


print("\nPolicies:")
print(
    policy_names
)


# ==============================================================
# Basic validation
# ==============================================================

assert len(rows) == 15

assert condition_counts[
    "original"
] == 5

assert condition_counts[
    "target_swap"
] == 5

assert condition_counts[
    "paraphrase_control"
] == 5

assert state_ids == [
    0,
    1,
    2,
    3,
    4,
]

assert policy_names == [
    "privileged_oracle_diagnostic_only"
]


all_controls_pass = all(
    check[
        "controls_pass"
    ]
    for check
    in control_checks
)


assert all_controls_pass


# ==============================================================
# Aggregate
# ==============================================================

condition_summary = (
    summarize_conditions(
        rows
    )
)


paired_summary = (
    summarize_paired_effects(
        rows
    )
)


# ==============================================================
# Print condition summaries
# ==============================================================

print("\n" + "=" * 80)
print("CONDITION-LEVEL SUMMARY")
print("=" * 80)


for condition in sorted(
    condition_summary
):

    summary = (
        condition_summary[
            condition
        ]
    )

    print("\nCondition:")
    print(
        condition
    )

    print(
        "Trials:",
        summary["n_trials"],
    )

    print(
        "Mean distance reduction:",
        summary[
            "distance_reduction"
        ][
            "mean"
        ],
    )

    print(
        "Mean physical alignment:",
        summary[
            "physical_target_alignment"
        ][
            "mean"
        ],
    )

    print(
        "Mean target-control margin:",
        summary[
            "target_control_margin"
        ][
            "mean"
        ],
    )

    print(
        "Task success rate:",
        summary[
            "task_success_rate"
        ],
    )


# ==============================================================
# Print paired effects
# ==============================================================

print("\n" + "=" * 80)
print("PAIRED INTERVENTION SUMMARY")
print("=" * 80)


print(
    "\nPaired states:",
    paired_summary[
        "n_paired_states"
    ],
)


print(
    "\nTarget-action change L2:"
)

print(
    json.dumps(
        paired_summary[
            "target_action_change_l2"
        ],
        indent=2,
    )
)


print(
    "\nTarget physical-trajectory "
    "change L2:"
)

print(
    json.dumps(
        paired_summary[
            "target_physical_change_l2"
        ],
        indent=2,
    )
)


print(
    "\nParaphrase action error L2:"
)

print(
    json.dumps(
        paired_summary[
            "paraphrase_action_error_l2"
        ],
        indent=2,
    )
)


print(
    "\nParaphrase physical error L2:"
)

print(
    json.dumps(
        paired_summary[
            "paraphrase_physical_error_l2"
        ],
        indent=2,
    )
)


print(
    "\nDiagnostic non-zero target "
    "action response rate:"
)

print(
    paired_summary[
        "diagnostic_nonzero_target_action_rate"
    ]
)


print(
    "\nDiagnostic exact paraphrase "
    "action invariance rate:"
)

print(
    paired_summary[
        "diagnostic_exact_paraphrase_action_rate"
    ]
)


# ==============================================================
# Save summary
# ==============================================================

experiment_summary = {
    "experiment_type":
        "diagnostic_oracle_infrastructure_validation",

    "n_trials":
        len(rows),

    "n_states":
        len(state_ids),

    "condition_counts":
        dict(
            condition_counts
        ),

    "policy_names":
        policy_names,

    "all_paired_controls_pass":
        all_controls_pass,

    "condition_summary":
        condition_summary,

    "paired_summary":
        paired_summary,

    "interpretation": {
        "learned_model_result":
            False,

        "purpose":
            (
                "Validate reusable multi-state "
                "causal evaluation infrastructure."
            ),

        "threshold_note":
            (
                "The 1e-8 diagnostic threshold "
                "checks deterministic equality/non-equality only. "
                "It is not a final causal-faithfulness threshold."
            ),
    },
}


with open(
    OUTPUT_JSON,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        experiment_summary,
        f,
        indent=2,
    )


# ==============================================================
# Final assertions
# ==============================================================

assert (
    paired_summary[
        "n_paired_states"
    ]
    == 5
)

assert (
    paired_summary[
        "diagnostic_nonzero_target_action_rate"
    ]
    == 1.0
)

assert (
    paired_summary[
        "diagnostic_exact_paraphrase_action_rate"
    ]
    == 1.0
)


print(
    "\nAll aggregation assertions passed."
)

print("\nSaved:")
print(
    OUTPUT_JSON
)

print("\n" + "=" * 80)
print("RESULT AGGREGATION COMPLETE")
print("=" * 80)
