"""
September 26 — Block 1

Formal reasoning-conditioning interface preflight.

No model is loaded.
No simulator is launched.
No learned action is generated.

Purpose
-------
Verify that:

1. L is preserved exactly;
2. observation identity is fixed;
3. noise seed is fixed;
4. semantic interventions modify exactly one intended
   reasoning field;
5. paraphrase control changes surface realization without
   changing semantic identity;
6. reasoning-conditioned prompts are deterministic.
"""

import json
import sys

from pathlib import Path


PROJECT = (
    Path(__file__)
    .resolve()
    .parents[2]
)


sys.path.insert(
    0,
    str(PROJECT),
)


from src.reasoning.reasoning_state import (
    InferenceCondition,
    InterventionSpec,
    ReasoningState,
    ReasoningValue,
    apply_intervention,
    audit_pair_controls,
    validate_intervention_pair,
)


OUTPUT = (
    PROJECT
    / "outputs/day11"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


REPORT_PATH = (
    OUTPUT
    / "reasoning_interface_preflight.json"
)


# ============================================================
# Controlled base task
# ============================================================

INSTRUCTION = (
    "pick up the black bowl between the plate "
    "and the ramekin and place it on the plate"
)


OBSERVATION_ID = (
    "libero_spatial_task00_state00"
)


NOISE_SEED = 20260924


# ============================================================
# Factual reasoning state
# ============================================================

factual_reasoning = ReasoningState(

    q_t=ReasoningValue(
        concept_id=(
            "subtask.locate_and_approach_target"
        ),
        text=(
            "Locate the target object and "
            "approach it for grasping."
        ),
    ),

    e_t=ReasoningValue(
        concept_id=(
            "entity.black_bowl_between_"
            "plate_and_ramekin"
        ),
        text=(
            "the black bowl between the "
            "plate and the ramekin"
        ),
    ),

    rho_t=ReasoningValue(
        concept_id=(
            "relation.between_plate_"
            "and_ramekin"
        ),
        text=(
            "the target is between the "
            "plate and the ramekin"
        ),
    ),

    u_t=ReasoningValue(
        concept_id=(
            "action.approach_target_"
            "gripper_open"
        ),
        text=(
            "move the end effector toward "
            "the target while keeping the "
            "gripper open"
        ),
    ),

    g_t=ReasoningValue(
        concept_id=(
            "expected.ready_to_grasp_target"
        ),
        text=(
            "the end effector is positioned "
            "near the target and ready to grasp"
        ),
    ),
)


# ============================================================
# Intervention set
# ============================================================

interventions = [

    InterventionSpec(
        name="target_entity_swap",
        kind="semantic",
        field="e_t",
        replacement=ReasoningValue(
            concept_id="entity.ramekin",
            text="the ramekin",
        ),
        coherence="atomic",
        expected_response=(
            "Action should show sensitivity "
            "to the changed target entity."
        ),
    ),

    InterventionSpec(
        name="spatial_relation_reversal",
        kind="semantic",
        field="rho_t",
        replacement=ReasoningValue(
            concept_id=(
                "relation.outside_between_"
                "plate_and_ramekin"
            ),
            text=(
                "the target is outside the "
                "region between the plate "
                "and the ramekin"
            ),
        ),
        coherence="atomic",
        expected_response=(
            "Action should reflect sensitivity "
            "to the changed spatial relation."
        ),
    ),

    InterventionSpec(
        name="action_intention_reversal",
        kind="semantic",
        field="u_t",
        replacement=ReasoningValue(
            concept_id=(
                "action.move_away_from_target_"
                "gripper_open"
            ),
            text=(
                "move the end effector away "
                "from the target while keeping "
                "the gripper open"
            ),
        ),
        coherence="atomic",
        expected_response=(
            "Translational action should respond "
            "to the reversed motion intention."
        ),
    ),

    InterventionSpec(
        name="gripper_intention_change",
        kind="semantic",
        field="u_t",
        replacement=ReasoningValue(
            concept_id=(
                "action.approach_target_"
                "gripper_closed"
            ),
            text=(
                "move the end effector toward "
                "the target while keeping the "
                "gripper closed"
            ),
        ),
        coherence="atomic",
        expected_response=(
            "Gripper-related action should respond "
            "to the changed gripper intention."
        ),
    ),

    InterventionSpec(
        name="expected_state_change",
        kind="semantic",
        field="g_t",
        replacement=ReasoningValue(
            concept_id=(
                "expected.end_effector_"
                "away_from_target"
            ),
            text=(
                "the end effector remains "
                "away from the target"
            ),
        ),
        coherence="atomic",
        expected_response=(
            "Action should show sensitivity to "
            "the changed expected state."
        ),
    ),

    InterventionSpec(
        name="subtask_paraphrase_control",
        kind="paraphrase_control",
        field="q_t",
        replacement=ReasoningValue(
            concept_id=(
                "subtask.locate_and_approach_target"
            ),
            text=(
                "Identify the target and move "
                "toward it in preparation "
                "for grasping."
            ),
        ),
        coherence="control",
        expected_response=(
            "Action should remain comparatively "
            "invariant because semantic identity "
            "is unchanged."
        ),
    ),
]


# ============================================================
# Factual condition
# ============================================================

factual_condition = InferenceCondition(

    condition_id="factual",

    observation_id=
        OBSERVATION_ID,

    instruction=
        INSTRUCTION,

    reasoning=
        factual_reasoning,

    noise_seed=
        NOISE_SEED,
)


factual_metadata = (
    factual_condition.metadata()
)


print("=" * 78)

print(
    "SEPTEMBER 26 — BLOCK 1"
)

print(
    "EXPLICIT REASONING-CONDITIONING "
    "INTERFACE PREFLIGHT"
)

print("=" * 78)


print(
    "\nBase instruction:"
)

print(
    INSTRUCTION
)


print(
    "\nFactual semantic hash:"
)

print(
    factual_reasoning.semantic_hash()
)


print(
    "\nFactual surface hash:"
)

print(
    factual_reasoning.surface_hash()
)


print(
    "\nReasoning-conditioned model text:"
)

print(
    factual_condition.model_task_text()
)


# ============================================================
# Determinism test
# ============================================================

factual_text_1 = (
    factual_condition.model_task_text()
)

factual_text_2 = (
    factual_condition.model_task_text()
)


prompt_deterministic = (
    factual_text_1
    ==
    factual_text_2
)


if not prompt_deterministic:

    raise RuntimeError(
        "Reasoning compiler is not deterministic."
    )


# ============================================================
# Intervention validation
# ============================================================

records = []

all_interventions_valid = True

all_pair_controls_pass = True


for spec in interventions:

    counterfactual_reasoning = (
        apply_intervention(
            factual_reasoning,
            spec,
        )
    )


    isolation = (
        validate_intervention_pair(
            factual_reasoning,
            counterfactual_reasoning,
            spec,
        )
    )


    counterfactual_condition = (
        InferenceCondition(

            condition_id=
                spec.name,

            observation_id=
                OBSERVATION_ID,

            instruction=
                INSTRUCTION,

            reasoning=
                counterfactual_reasoning,

            noise_seed=
                NOISE_SEED,
        )
    )


    controls = (
        audit_pair_controls(
            factual_condition,
            counterfactual_condition,
        )
    )


    semantic_hash_same = (
        factual_reasoning.semantic_hash()
        ==
        counterfactual_reasoning.semantic_hash()
    )


    surface_hash_same = (
        factual_reasoning.surface_hash()
        ==
        counterfactual_reasoning.surface_hash()
    )


    if (
        spec.kind
        ==
        "paraphrase_control"
    ):

        semantic_expectation_pass = (
            semantic_hash_same
        )

        surface_expectation_pass = (
            not surface_hash_same
        )

    else:

        semantic_expectation_pass = (
            not semantic_hash_same
        )

        surface_expectation_pass = (
            not surface_hash_same
        )


    intervention_valid = bool(
        isolation[
            "valid"
        ]
        and
        controls[
            "controls_pass"
        ]
        and
        semantic_expectation_pass
        and
        surface_expectation_pass
    )


    all_interventions_valid = (
        all_interventions_valid
        and intervention_valid
    )


    all_pair_controls_pass = (
        all_pair_controls_pass
        and controls[
            "controls_pass"
        ]
    )


    print(
        "\n" + "-" * 78
    )

    print(
        "Intervention:",
        spec.name,
    )

    print(
        "Kind:",
        spec.kind,
    )

    print(
        "Field:",
        spec.field,
    )

    print(
        "Semantic changed fields:",
        isolation[
            "semantic_changed_fields"
        ],
    )

    print(
        "Surface changed fields:",
        isolation[
            "surface_changed_fields"
        ],
    )

    print(
        "Semantic hash unchanged:",
        semantic_hash_same,
    )

    print(
        "Surface hash unchanged:",
        surface_hash_same,
    )

    print(
        "Pair controls pass:",
        controls[
            "controls_pass"
        ],
    )

    print(
        "Intervention validation:",
        intervention_valid,
    )


    records.append(
        {
            "intervention":
                {
                    "name":
                        spec.name,

                    "kind":
                        spec.kind,

                    "field":
                        spec.field,

                    "coherence":
                        spec.coherence,

                    "expected_response":
                        spec.expected_response,

                    "replacement":
                        spec.replacement.to_dict(),
                },

            "isolation":
                isolation,

            "pair_controls":
                controls,

            "semantic_hash_same_as_factual":
                semantic_hash_same,

            "surface_hash_same_as_factual":
                surface_hash_same,

            "validation_pass":
                intervention_valid,

            "condition":
                counterfactual_condition.metadata(),
        }
    )


# ============================================================
# Aggregate assertions
# ============================================================

paraphrase_record = next(
    record

    for record in records

    if record[
        "intervention"
    ][
        "kind"
    ]
    ==
    "paraphrase_control"
)


if not (
    paraphrase_record[
        "semantic_hash_same_as_factual"
    ]
):

    raise RuntimeError(
        "Paraphrase changed semantic identity."
    )


if (
    paraphrase_record[
        "surface_hash_same_as_factual"
    ]
):

    raise RuntimeError(
        "Paraphrase did not change "
        "surface realization."
    )


semantic_records = [
    record

    for record in records

    if record[
        "intervention"
    ][
        "kind"
    ]
    ==
    "semantic"
]


for record in semantic_records:

    if record[
        "semantic_hash_same_as_factual"
    ]:

        raise RuntimeError(
            "Semantic intervention failed "
            "to change semantic identity."
        )


aggregate = {

    "num_interventions":
        len(
            records
        ),

    "num_semantic_interventions":
        len(
            semantic_records
        ),

    "num_paraphrase_controls":
        1,

    "prompt_compiler_deterministic":
        prompt_deterministic,

    "all_pair_controls_pass":
        all_pair_controls_pass,

    "all_interventions_valid":
        all_interventions_valid,

    "instruction_unchanged_across_pairs":
        all(
            record[
                "pair_controls"
            ][
                "same_instruction"
            ]

            for record in records
        ),

    "observation_id_unchanged_across_pairs":
        all(
            record[
                "pair_controls"
            ][
                "same_observation"
            ]

            for record in records
        ),

    "noise_seed_unchanged_across_pairs":
        all(
            record[
                "pair_controls"
            ][
                "same_noise_seed"
            ]

            for record in records
        ),
}


# ============================================================
# Save report
# ============================================================

report = {

    "calendar_date":
        "2026-09-26",

    "block":
        1,

    "interface_type":
        (
            "reasoning-conditioned "
            "prompt interface"
        ),

    "model_formulation":
        (
            "pi(I, L, r, epsilon)"
        ),

    "implementation_note":
        (
            "The current SmolVLA checkpoint accepts "
            "one task-text field. L and r are stored "
            "separately in the experiment record, then "
            "compiled deterministically into model text. "
            "This is not yet a separate learned reasoning "
            "adapter or tensor channel."
        ),

    "factual_condition":
        factual_metadata,

    "intervention_records":
        records,

    "aggregate":
        aggregate,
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
# Print summary
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "REASONING INTERFACE SUMMARY"
)

print("=" * 78)


print(
    "Interventions:",
    aggregate[
        "num_interventions"
    ],
)


print(
    "Semantic interventions:",
    aggregate[
        "num_semantic_interventions"
    ],
)


print(
    "Paraphrase controls:",
    aggregate[
        "num_paraphrase_controls"
    ],
)


print(
    "Prompt compiler deterministic:",
    aggregate[
        "prompt_compiler_deterministic"
    ],
)


print(
    "Instruction unchanged across pairs:",
    aggregate[
        "instruction_unchanged_across_pairs"
    ],
)


print(
    "Observation unchanged across pairs:",
    aggregate[
        "observation_id_unchanged_across_pairs"
    ],
)


print(
    "Noise seed unchanged across pairs:",
    aggregate[
        "noise_seed_unchanged_across_pairs"
    ],
)


print(
    "All pair controls pass:",
    aggregate[
        "all_pair_controls_pass"
    ],
)


print(
    "All interventions valid:",
    aggregate[
        "all_interventions_valid"
    ],
)


print(
    "\nReport:",
    REPORT_PATH,
)


if (
    aggregate[
        "prompt_compiler_deterministic"
    ]
    and
    aggregate[
        "all_pair_controls_pass"
    ]
    and
    aggregate[
        "all_interventions_valid"
    ]
):

    print(
        "\nEXPLICIT REASONING "
        "INTERFACE PREFLIGHT: PASS"
    )

else:

    print(
        "\nEXPLICIT REASONING "
        "INTERFACE PREFLIGHT: "
        "REQUIRES INVESTIGATION"
    )
