"""
Compact controlled reasoning conditions for
LIBERO-Spatial task 0.

These model-facing phrases are intentionally concise
because SmolVLA preprocessing limits the language sequence.
Semantic concept IDs remain separate from surface text.
"""

from src.reasoning.reasoning_state import (
    InferenceCondition,
    InterventionSpec,
    ReasoningState,
    ReasoningValue,
)


INSTRUCTION = (
    "pick up the black bowl between the plate "
    "and the ramekin and place it on the plate"
)

OBSERVATION_ID = (
    "libero_spatial_task00_state00"
)

NOISE_SEED = 20260924


FACTUAL_REASONING = ReasoningState(

    q_t=ReasoningValue(
        concept_id=(
            "subtask.locate_and_approach_target"
        ),
        text="approach",
    ),

    e_t=ReasoningValue(
        concept_id=(
            "entity.black_bowl_between_"
            "plate_and_ramekin"
        ),
        text="black bowl",
    ),

    rho_t=ReasoningValue(
        concept_id=(
            "relation.between_plate_"
            "and_ramekin"
        ),
        text="between plate and ramekin",
    ),

    u_t=ReasoningValue(
        concept_id=(
            "action.approach_target_"
            "gripper_open"
        ),
        text="approach gripper open",
    ),

    g_t=ReasoningValue(
        concept_id=(
            "expected.ready_to_grasp_target"
        ),
        text="ready grasp",
    ),
)


INTERVENTIONS = [

    InterventionSpec(
        name="target_entity_swap",
        kind="semantic",
        field="e_t",
        replacement=ReasoningValue(
            concept_id="entity.ramekin",
            text="ramekin",
        ),
        coherence="atomic",
        expected_response=(
            "Action sensitivity to target change."
        ),
    ),

    InterventionSpec(
        name="spatial_relation_reversal",
        kind="semantic",
        field="rho_t",
        replacement=ReasoningValue(
            concept_id=(
                "relation.not_between_plate_"
                "and_ramekin"
            ),
            text=(
                "not between plate and ramekin"
            ),
        ),
        coherence="atomic",
        expected_response=(
            "Action sensitivity to spatial "
            "relation change."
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
            text="move away gripper open",
        ),
        coherence="atomic",
        expected_response=(
            "Translation should respond to "
            "reversed motion intention."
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
            text="approach gripper closed",
        ),
        coherence="atomic",
        expected_response=(
            "Gripper action should respond to "
            "changed gripper intention."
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
            text="remain away",
        ),
        coherence="atomic",
        expected_response=(
            "Action sensitivity to changed "
            "expected state."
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
            text="move closer",
        ),
        coherence="control",
        expected_response=(
            "Comparative invariance because "
            "semantic identity is unchanged."
        ),
    ),
]


FACTUAL_CONDITION = InferenceCondition(
    condition_id="factual",
    observation_id=OBSERVATION_ID,
    instruction=INSTRUCTION,
    reasoning=FACTUAL_REASONING,
    noise_seed=NOISE_SEED,
)
