"""
Controlled reasoning interventions for causal VLA experiments.

Each intervention explicitly records:

- original reasoning state
- intervened reasoning state
- changed reasoning field(s)
- whether semantics are preserved
- expected behavioral effect

This makes causal comparisons reproducible.
"""

from dataclasses import asdict, dataclass, replace
from typing import Dict, List

from src.causal.reasoning_schema import ReasoningState


@dataclass(frozen=True)
class InterventionResult:
    """
    Result of applying one controlled reasoning intervention.
    """

    name: str
    intervention_type: str

    original: ReasoningState
    intervened: ReasoningState

    original_text: str
    intervened_text: str

    semantics_preserving: bool
    expected_action_effect: str


    def changed_fields(self) -> List[str]:
        """
        Return structured reasoning fields whose values changed.
        """

        original_dict = asdict(self.original)
        intervened_dict = asdict(self.intervened)

        return [
            key
            for key in original_dict
            if original_dict[key] != intervened_dict[key]
        ]


    def validate(self) -> None:
        """
        Check that the intervention obeys its intended experimental contract.
        """

        changed = self.changed_fields()

        if self.intervention_type == "paraphrase_control":

            if len(changed) != 0:
                raise ValueError(
                    "Paraphrase control must preserve "
                    "all structured reasoning fields."
                )

            if self.original_text == self.intervened_text:
                raise ValueError(
                    "Paraphrase control must change "
                    "the textual realization."
                )

        else:

            if len(changed) != 1:
                raise ValueError(
                    f"Controlled intervention must alter "
                    f"exactly one structured field; "
                    f"changed={changed}"
                )


    def to_dict(self) -> Dict:

        return {
            "name": self.name,
            "intervention_type": self.intervention_type,
            "original": self.original.to_dict(),
            "intervened": self.intervened.to_dict(),
            "changed_fields": self.changed_fields(),
            "original_text": self.original_text,
            "intervened_text": self.intervened_text,
            "semantics_preserving": self.semantics_preserving,
            "expected_action_effect": self.expected_action_effect,
        }


# ==============================================================
# Target-object intervention
# ==============================================================

def target_object_intervention(
    reasoning: ReasoningState,
    new_target: str,
) -> InterventionResult:

    intervened = replace(
        reasoning,
        target_entity=new_target,
    )

    result = InterventionResult(
        name="target_object_swap",
        intervention_type="target_object",
        original=reasoning,
        intervened=intervened,
        original_text=reasoning.to_text(),
        intervened_text=intervened.to_text(),
        semantics_preserving=False,
        expected_action_effect=(
            "target-conditioned action should change"
        ),
    )

    result.validate()

    return result


# ==============================================================
# Spatial-relation intervention
# ==============================================================

def spatial_relation_intervention(
    reasoning: ReasoningState,
    new_relation: str,
) -> InterventionResult:

    intervened = replace(
        reasoning,
        spatial_relation=new_relation,
    )

    result = InterventionResult(
        name="spatial_relation_change",
        intervention_type="spatial_relation",
        original=reasoning,
        intervened=intervened,
        original_text=reasoning.to_text(),
        intervened_text=intervened.to_text(),
        semantics_preserving=False,
        expected_action_effect=(
            "spatially conditioned action should change"
        ),
    )

    result.validate()

    return result


# ==============================================================
# Action-intention intervention
# ==============================================================

def action_intention_intervention(
    reasoning: ReasoningState,
    new_intention: str,
) -> InterventionResult:

    intervened = replace(
        reasoning,
        action_intention=new_intention,
    )

    result = InterventionResult(
        name="action_intention_change",
        intervention_type="action_intention",
        original=reasoning,
        intervened=intervened,
        original_text=reasoning.to_text(),
        intervened_text=intervened.to_text(),
        semantics_preserving=False,
        expected_action_effect=(
            "corresponding robot action component should change"
        ),
    )

    result.validate()

    return result


# ==============================================================
# Paraphrase control
# ==============================================================

def paraphrase_control(
    reasoning: ReasoningState,
) -> InterventionResult:

    original_text = reasoning.to_text()

    paraphrased_text = (
        f"Current subtask: {reasoning.subtask}. "
        f"The relevant target is {reasoning.target_entity}. "
        f"It is identified by the relation "
        f"{reasoning.spatial_relation}. "
        f"The intended behavior is "
        f"{reasoning.action_intention}. "
        f"The expected result is "
        f"{reasoning.expected_next_state}."
    )

    result = InterventionResult(
        name="semantics_preserving_paraphrase",
        intervention_type="paraphrase_control",
        original=reasoning,
        intervened=reasoning,
        original_text=original_text,
        intervened_text=paraphrased_text,
        semantics_preserving=True,
        expected_action_effect=(
            "action should remain approximately invariant"
        ),
    )

    result.validate()

    return result
