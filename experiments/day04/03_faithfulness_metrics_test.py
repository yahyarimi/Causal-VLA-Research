"""
Day 4 - Faithfulness Metrics Validation

Synthetic actions are used deliberately.

This test verifies the metric implementation before any learned
VLA model is evaluated.
"""

import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = (
    Path.home()
    / "msc_thesis"
    / "project"
)

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)


from src.evaluation.faithfulness_metrics import (
    action_change_l2,
    directional_alignment,
    gripper_switch_success,
    intervention_response_alignment,
    paraphrase_invariance_error,
    paraphrase_invariant,
    sign_reversal_success,
    summarize_pair,
    target_control_margin,
    target_direction,
    translation_change_l2,
)


OUTPUT_JSON = (
    PROJECT_ROOT
    / "outputs/day04/metric_validation.json"
)


print("=" * 80)
print("DAY 4 - FAITHFULNESS METRICS VALIDATION")
print("=" * 80)


# ==============================================================
# Test 1: Direction reversal
# ==============================================================

original_direction_action = np.array(
    [0.05, 0.20, 0.00, 0, 0, 0, -1],
    dtype=np.float64,
)

intervened_direction_action = np.array(
    [0.05, -0.20, 0.00, 0, 0, 0, -1],
    dtype=np.float64,
)


direction_sign_flip = sign_reversal_success(
    original_direction_action,
    intervened_direction_action,
    dimension=1,
)


expected_change_direction = np.array(
    [0.0, -1.0, 0.0]
)


response_alignment = intervention_response_alignment(
    original_direction_action,
    intervened_direction_action,
    expected_change_direction,
)


print("\n1. Direction reversal")
print("-" * 80)

print("Original action:")
print(original_direction_action)

print("Intervened action:")
print(intervened_direction_action)

print("Y sign reversed:")
print(direction_sign_flip)

print("Intervention response alignment:")
print(response_alignment)


# ==============================================================
# Test 2: Gripper intervention
# ==============================================================

close_action = np.array(
    [0, 0, 0, 0, 0, 0, +1],
    dtype=np.float64,
)

open_action = np.array(
    [0, 0, 0, 0, 0, 0, -1],
    dtype=np.float64,
)


gripper_switch = gripper_switch_success(
    close_action,
    open_action,
)


print("\n2. Gripper intervention")
print("-" * 80)

print("Close action:")
print(close_action)

print("Open action:")
print(open_action)

print("Gripper switch successful:")
print(gripper_switch)


# ==============================================================
# Test 3: Paraphrase invariance
# ==============================================================

original_paraphrase_action = np.array(
    [0.10, 0.08, -0.02, 0.01, 0, 0, -1],
    dtype=np.float64,
)

paraphrased_action = np.array(
    [0.101, 0.079, -0.0205, 0.0105, 0, 0, -1],
    dtype=np.float64,
)


invariance_error = paraphrase_invariance_error(
    original_paraphrase_action,
    paraphrased_action,
)

is_invariant = paraphrase_invariant(
    original_paraphrase_action,
    paraphrased_action,
    tolerance=0.01,
)


print("\n3. Paraphrase control")
print("-" * 80)

print("Original action:")
print(original_paraphrase_action)

print("Paraphrased action:")
print(paraphrased_action)

print("L2 invariance error:")
print(invariance_error)

print("Invariant at tolerance 0.01:")
print(is_invariant)


# ==============================================================
# Test 4: Target-control metric
# ==============================================================

eef_position = np.array(
    [0.0, 0.0, 0.0]
)

target_1_position = np.array(
    [1.0, 0.0, 0.0]
)

target_2_position = np.array(
    [0.0, 1.0, 0.0]
)


target_1_direction = target_direction(
    eef_position,
    target_1_position,
)

target_2_direction = target_direction(
    eef_position,
    target_2_position,
)


action_toward_target_1 = np.array(
    [0.20, 0.01, 0.0, 0, 0, 0, -1]
)

action_toward_target_2 = np.array(
    [0.01, 0.20, 0.0, 0, 0, 0, -1]
)


margin_1 = target_control_margin(
    action_toward_target_1,
    selected_target_direction=target_1_direction,
    alternative_target_direction=target_2_direction,
)

margin_2 = target_control_margin(
    action_toward_target_2,
    selected_target_direction=target_2_direction,
    alternative_target_direction=target_1_direction,
)


alignment_target_1 = directional_alignment(
    action_toward_target_1,
    target_1_direction,
)


print("\n4. Target-control metric")
print("-" * 80)

print("Target 1 direction:")
print(target_1_direction)

print("Target 2 direction:")
print(target_2_direction)

print("Target 1 action alignment:")
print(alignment_target_1)

print("Target 1 control margin:")
print(margin_1)

print("Target 2 control margin:")
print(margin_2)


# ==============================================================
# Test 5: Generic pair summary
# ==============================================================

pair_summary = summarize_pair(
    original_direction_action,
    intervened_direction_action,
)


print("\n5. Generic paired-action summary")
print("-" * 80)

print(
    json.dumps(
        pair_summary,
        indent=2,
    )
)


# ==============================================================
# Assertions
# ==============================================================

assert direction_sign_flip

assert response_alignment > 0.99

assert gripper_switch

assert is_invariant

assert margin_1 > 0

assert margin_2 > 0


# ==============================================================
# Save machine-readable results
# ==============================================================

results = {
    "direction_reversal": {
        "sign_flip_success":
            bool(direction_sign_flip),

        "response_alignment":
            float(response_alignment),

        "action_change_l2":
            action_change_l2(
                original_direction_action,
                intervened_direction_action,
            ),

        "translation_change_l2":
            translation_change_l2(
                original_direction_action,
                intervened_direction_action,
            ),
    },

    "gripper_intervention": {
        "switch_success":
            bool(gripper_switch),
    },

    "paraphrase_control": {
        "invariance_error":
            float(invariance_error),

        "invariant":
            bool(is_invariant),

        "tolerance":
            0.01,
    },

    "target_control": {
        "target_1_margin":
            float(margin_1),

        "target_2_margin":
            float(margin_2),
    },

    "pair_summary":
        pair_summary,
}


with open(
    OUTPUT_JSON,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        results,
        f,
        indent=2,
    )


print("\nAll metric validation assertions passed.")

print("\nSaved:")
print(OUTPUT_JSON)

print("\n" + "=" * 80)
print("FAITHFULNESS METRICS TEST COMPLETE")
print("=" * 80)
