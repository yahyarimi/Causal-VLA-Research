"""
Structured reasoning representation for causal VLA experiments.

Thesis:
Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation.

A reasoning state is represented as:

    r = (subtask,
         target_entity,
         spatial_relation,
         action_intention,
         expected_next_state)

This explicit representation lets us intervene on one reasoning
component while keeping the remaining experimental variables fixed.
"""

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class ReasoningState:
    """
    Structured representation of one reasoning state.

    Attributes
    ----------
    subtask:
        Current manipulation subtask.

    target_entity:
        Object or destination currently being acted upon.

    spatial_relation:
        Relevant relationship used to identify or reach the target.

    action_intention:
        Intended robot behavior.

    expected_next_state:
        Predicted physical result if the intended action is executed.
    """

    subtask: str
    target_entity: str
    spatial_relation: str
    action_intention: str
    expected_next_state: str


    def to_dict(self) -> Dict[str, str]:
        """
        Convert reasoning state to a serializable dictionary.
        """

        return asdict(self)


    def to_text(self) -> str:
        """
        Produce a controlled natural-language rendering.

        This is not free-form chain-of-thought.
        It is a deterministic textual representation of
        the structured experimental variables.
        """

        return (
            f"Subtask: {self.subtask}. "
            f"Target: {self.target_entity}. "
            f"Spatial relation: {self.spatial_relation}. "
            f"Action intention: {self.action_intention}. "
            f"Expected next state: {self.expected_next_state}."
        )


def make_task0_approach_reasoning() -> ReasoningState:
    """
    Canonical reasoning state for the first development task in
    LIBERO-Spatial.
    """

    return ReasoningState(
        subtask="approach_target",
        target_entity="akita_black_bowl_1",
        spatial_relation=(
            "between plate_1 and "
            "glazed_rim_porcelain_ramekin_1"
        ),
        action_intention="move_toward_target",
        expected_next_state=(
            "end_effector_closer_to_target"
        ),
    )
