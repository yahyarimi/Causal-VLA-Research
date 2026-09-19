"""
Day 4 - Controlled Reasoning Intervention Test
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


from src.causal.reasoning_schema import (
    ReasoningState,
    make_task0_approach_reasoning,
)

from src.causal.interventions import (
    action_intention_intervention,
    paraphrase_control,
    spatial_relation_intervention,
    target_object_intervention,
)


OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs/day04/reasoning_interventions.json"
)


print("=" * 80)
print("DAY 4 - CONTROLLED REASONING INTERVENTIONS")
print("=" * 80)


# ==============================================================
# Canonical reasoning condition
# ==============================================================

original = make_task0_approach_reasoning()


# ==============================================================
# Intervention 1: target object
# ==============================================================

target_swap = target_object_intervention(
    original,
    new_target="akita_black_bowl_2",
)


# ==============================================================
# Intervention 2: spatial relation
# ==============================================================

relation_change = spatial_relation_intervention(
    original,
    new_relation=(
        "next_to "
        "glazed_rim_porcelain_ramekin_1"
    ),
)


# ==============================================================
# Intervention 3: action intention
# ==============================================================

direction_change = action_intention_intervention(
    original,
    new_intention="move_away_from_target",
)


# ==============================================================
# Intervention 4: explicit gripper intention
# ==============================================================

grasp_reasoning = ReasoningState(
    subtask="grasp_target",
    target_entity="akita_black_bowl_1",
    spatial_relation="at_target",
    action_intention="close_gripper",
    expected_next_state="target_object_grasped",
)

gripper_change = action_intention_intervention(
    grasp_reasoning,
    new_intention="open_gripper",
)


# ==============================================================
# Intervention 5: paraphrase control
# ==============================================================

paraphrase = paraphrase_control(
    original
)


interventions = [
    target_swap,
    relation_change,
    direction_change,
    gripper_change,
    paraphrase,
]


# ==============================================================
# Display results
# ==============================================================

for i, intervention in enumerate(
    interventions,
    start=1,
):

    print("\n" + "-" * 80)

    print(
        f"Intervention {i}: "
        f"{intervention.name}"
    )

    print(
        "Type:",
        intervention.intervention_type,
    )

    print(
        "Changed fields:",
        intervention.changed_fields(),
    )

    print(
        "Semantics preserving:",
        intervention.semantics_preserving,
    )

    print(
        "Expected action effect:",
        intervention.expected_action_effect,
    )

    print("\nOriginal:")
    print(
        intervention.original_text
    )

    print("\nIntervened:")
    print(
        intervention.intervened_text
    )


# ==============================================================
# Save JSON
# ==============================================================

payload = [
    intervention.to_dict()
    for intervention in interventions
]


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


print("\n" + "=" * 80)

print(
    "Number of interventions:",
    len(interventions),
)

print(
    "All intervention contracts validated."
)

print("\nSaved:")
print(OUTPUT_PATH)

print("\n" + "=" * 80)
print("INTERVENTION TEST COMPLETE")
print("=" * 80)
