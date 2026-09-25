"""
Explicit reasoning-state interface for controlled VLA experiments.

The core reasoning state is

    r_t = (q_t, e_t, rho_t, u_t, g_t)

where:

    q_t   current subtask
    e_t   target entity
    rho_t spatial relation
    u_t   action intention
    g_t   expected resulting state

Each field stores:

1. a semantic concept identifier;
2. a human-readable surface realization.

This distinction allows semantic interventions to be separated from
semantics-preserving paraphrase controls.

Important
---------
The current SmolVLA checkpoint exposes one textual task input rather
than a dedicated reasoning tensor/channel.

Therefore this module implements a deterministic experimental compiler

    (L, r) -> model text

while retaining L and r separately in the experiment record.

This is a reasoning-conditioned prompt interface, not yet a learned
reasoning adapter.
"""

from __future__ import annotations

import hashlib
import json

from dataclasses import (
    asdict,
    dataclass,
    replace,
)

from typing import Literal


# ============================================================
# Reasoning field names
# ============================================================

ReasoningFieldName = Literal[
    "q_t",
    "e_t",
    "rho_t",
    "u_t",
    "g_t",
]


FIELD_ORDER: tuple[
    ReasoningFieldName,
    ...
] = (
    "q_t",
    "e_t",
    "rho_t",
    "u_t",
    "g_t",
)


FIELD_LABELS = {
    "q_t": "subtask",
    "e_t": "target_entity",
    "rho_t": "spatial_relation",
    "u_t": "action_intention",
    "g_t": "expected_state",
}


# ============================================================
# Hash helpers
# ============================================================

def sha256_text(
    value: str,
) -> str:

    return hashlib.sha256(
        value.encode(
            "utf-8"
        )
    ).hexdigest()


def canonical_json(
    value,
) -> str:

    return json.dumps(
        value,
        sort_keys=True,
        separators=(
            ",",
            ":",
        ),
        ensure_ascii=False,
    )


# ============================================================
# Reasoning value
# ============================================================

@dataclass(
    frozen=True
)
class ReasoningValue:

    concept_id: str

    text: str


    def __post_init__(
        self,
    ) -> None:

        if not isinstance(
            self.concept_id,
            str,
        ):
            raise TypeError(
                "concept_id must be str."
            )

        if not isinstance(
            self.text,
            str,
        ):
            raise TypeError(
                "text must be str."
            )

        if not self.concept_id.strip():
            raise ValueError(
                "concept_id must be non-empty."
            )

        if not self.text.strip():
            raise ValueError(
                "text must be non-empty."
            )


    def to_dict(
        self,
    ) -> dict:

        return {
            "concept_id":
                self.concept_id,

            "text":
                self.text,
        }


# ============================================================
# Reasoning state
# ============================================================

@dataclass(
    frozen=True
)
class ReasoningState:

    q_t: ReasoningValue

    e_t: ReasoningValue

    rho_t: ReasoningValue

    u_t: ReasoningValue

    g_t: ReasoningValue


    def semantic_dict(
        self,
    ) -> dict:

        return {
            field:
                getattr(
                    self,
                    field,
                ).concept_id

            for field in FIELD_ORDER
        }


    def surface_dict(
        self,
    ) -> dict:

        return {
            field:
                getattr(
                    self,
                    field,
                ).text

            for field in FIELD_ORDER
        }


    def full_dict(
        self,
    ) -> dict:

        return {
            field:
                getattr(
                    self,
                    field,
                ).to_dict()

            for field in FIELD_ORDER
        }


    def semantic_hash(
        self,
    ) -> str:

        return sha256_text(
            canonical_json(
                self.semantic_dict()
            )
        )


    def surface_hash(
        self,
    ) -> str:

        return sha256_text(
            canonical_json(
                self.surface_dict()
            )
        )


    def replace_field(
        self,
        field:
            ReasoningFieldName,
        value:
            ReasoningValue,
    ) -> "ReasoningState":

        if field not in FIELD_ORDER:

            raise ValueError(
                f"Unknown reasoning field: "
                f"{field}"
            )


        return replace(
            self,
            **{
                field:
                    value
            },
        )


    def changed_semantic_fields(
        self,
        other:
            "ReasoningState",
    ) -> list[str]:

        return [
            field

            for field in FIELD_ORDER

            if (
                getattr(
                    self,
                    field,
                ).concept_id
                !=
                getattr(
                    other,
                    field,
                ).concept_id
            )
        ]


    def changed_surface_fields(
        self,
        other:
            "ReasoningState",
    ) -> list[str]:

        return [
            field

            for field in FIELD_ORDER

            if (
                getattr(
                    self,
                    field,
                ).text
                !=
                getattr(
                    other,
                    field,
                ).text
            )
        ]


    def render_for_model(
        self,
    ) -> str:

        lines = [
            "<reasoning_context>",
        ]


        for field in FIELD_ORDER:

            label = (
                FIELD_LABELS[
                    field
                ]
            )

            value = (
                getattr(
                    self,
                    field,
                ).text
            )

            lines.append(
                f"{label}: {value}"
            )


        lines.append(
            "</reasoning_context>"
        )


        return "\n".join(
            lines
        )


# ============================================================
# Prompt composition
# ============================================================

REASONING_SEPARATOR = (
    "\n\n"
)


def compose_reasoning_conditioned_task(
    instruction: str,
    reasoning:
        ReasoningState,
) -> str:

    """
    Compile L and r into the single text field currently
    accepted by SmolVLA.

    The original instruction is preserved byte-for-byte as
    the exact prefix of the resulting model text.
    """

    if not isinstance(
        instruction,
        str,
    ):
        raise TypeError(
            "instruction must be str."
        )


    if not instruction:

        raise ValueError(
            "instruction must be non-empty."
        )


    return (
        instruction
        +
        REASONING_SEPARATOR
        +
        reasoning.render_for_model()
    )


# ============================================================
# Intervention specification
# ============================================================

InterventionKind = Literal[
    "semantic",
    "paraphrase_control",
]


InterventionCoherence = Literal[
    "atomic",
    "coherent",
    "control",
]


@dataclass(
    frozen=True
)
class InterventionSpec:

    name: str

    kind: InterventionKind

    field: ReasoningFieldName

    replacement: ReasoningValue
    coherence: InterventionCoherence

    expected_response: str


    def __post_init__(
        self,
    ) -> None:

        if not self.name.strip():

            raise ValueError(
                "Intervention name cannot "
                "be empty."
            )


        if self.field not in FIELD_ORDER:

            raise ValueError(
                f"Unknown reasoning field: "
                f"{self.field}"
            )


# ============================================================
# Apply intervention
# ============================================================

def apply_intervention(
    factual:
        ReasoningState,
    intervention:
        InterventionSpec,
) -> ReasoningState:

    return factual.replace_field(
        intervention.field,
        intervention.replacement,
    )


# ============================================================
# Validate intervention isolation
# ============================================================

def validate_intervention_pair(
    factual:
        ReasoningState,
    counterfactual:
        ReasoningState,
    intervention:
        InterventionSpec,
) -> dict:

    semantic_changes = (
        factual.changed_semantic_fields(
            counterfactual
        )
    )


    surface_changes = (
        factual.changed_surface_fields(
            counterfactual
        )
    )


    if intervention.kind == "semantic":

        valid = (
            semantic_changes
            ==
            [
                intervention.field
            ]
            and
            surface_changes
            ==
            [
                intervention.field
            ]
        )


    elif (
        intervention.kind
        ==
        "paraphrase_control"
    ):

        valid = (
            semantic_changes
            ==
            []
            and
            surface_changes
            ==
            [
                intervention.field
            ]
        )


    else:

        raise ValueError(
            f"Unsupported intervention "
            f"kind: "
            f"{intervention.kind}"
        )


    return {
        "valid":
            bool(
                valid
            ),

        "semantic_changed_fields":
            semantic_changes,

        "surface_changed_fields":
            surface_changes,
    }


# ============================================================
# Full inference condition
# ============================================================

@dataclass(
    frozen=True
)
class InferenceCondition:

    condition_id: str

    observation_id: str

    instruction: str

    reasoning: ReasoningState

    noise_seed: int


    def model_task_text(
        self,
    ) -> str:

        return (
            compose_reasoning_conditioned_task(
                self.instruction,
                self.reasoning,
            )
        )


    def metadata(
        self,
    ) -> dict:

        model_text = (
            self.model_task_text()
        )


        return {
            "condition_id":
                self.condition_id,

            "observation_id":
                self.observation_id,

            "instruction":
                self.instruction,

            "instruction_sha256":
                sha256_text(
                    self.instruction
                ),

            "reasoning":
                self.reasoning.full_dict(),

            "reasoning_semantic_hash":
                self.reasoning.semantic_hash(),

            "reasoning_surface_hash":
                self.reasoning.surface_hash(),

            "noise_seed":
                int(
                    self.noise_seed
                ),

            "model_task_text":
                model_text,

            "model_task_text_sha256":
                sha256_text(
                    model_text
                ),
        }


# ============================================================
# Pairwise control audit
# ============================================================

def audit_pair_controls(
    factual:
        InferenceCondition,
    intervention:
        InferenceCondition,
) -> dict:

    same_observation = (
        factual.observation_id
        ==
        intervention.observation_id
    )


    same_instruction = (
        factual.instruction
        ==
        intervention.instruction
    )


    same_instruction_hash = (
        sha256_text(
            factual.instruction
        )
        ==
        sha256_text(
            intervention.instruction
        )
    )


    same_noise_seed = (
        factual.noise_seed
        ==
        intervention.noise_seed
    )


    factual_text = (
        factual.model_task_text()
    )


    intervention_text = (
        intervention.model_task_text()
    )


    instruction_exact_prefix = (
        factual_text[
            :len(
                factual.instruction
            )
        ]
        ==
        factual.instruction
        and
        intervention_text[
            :len(
                intervention.instruction
            )
        ]
        ==
        intervention.instruction
    )


    return {
        "same_observation":
            same_observation,

        "same_instruction":
            same_instruction,

        "same_instruction_hash":
            same_instruction_hash,

        "same_noise_seed":
            same_noise_seed,

        "instruction_preserved_as_exact_prefix":
            instruction_exact_prefix,

        "controls_pass":
            bool(
                same_observation
                and
                same_instruction
                and
                same_instruction_hash
                and
                same_noise_seed
                and
                instruction_exact_prefix
            ),
    }
