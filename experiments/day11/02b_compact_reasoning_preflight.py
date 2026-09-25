"""
September 26 — Block 2

Compact reasoning-interface preflight after the original
verbose serialization failed the SmolVLA tokenization audit.

No model inference is performed.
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
    apply_intervention,
    audit_pair_controls,
    validate_intervention_pair,
)

from src.reasoning.libero_task0_conditions import (
    FACTUAL_CONDITION,
    FACTUAL_REASONING,
    INTERVENTIONS,
    INSTRUCTION,
    NOISE_SEED,
    OBSERVATION_ID,
)


OUTPUT = (
    PROJECT
    / "outputs/day11"
)

REPORT_PATH = (
    OUTPUT
    / "reasoning_interface_preflight_v2.json"
)


records = []


print("=" * 78)
print("COMPACT REASONING INTERFACE PREFLIGHT — V2")
print("=" * 78)

print(
    "\nFactual model text:"
)

print(
    FACTUAL_CONDITION.model_task_text()
)


for spec in INTERVENTIONS:

    reasoning = apply_intervention(
        FACTUAL_REASONING,
        spec,
    )


    isolation = (
        validate_intervention_pair(
            FACTUAL_REASONING,
            reasoning,
            spec,
        )
    )


    condition = InferenceCondition(
        condition_id=spec.name,
        observation_id=OBSERVATION_ID,
        instruction=INSTRUCTION,
        reasoning=reasoning,
        noise_seed=NOISE_SEED,
    )


    controls = audit_pair_controls(
        FACTUAL_CONDITION,
        condition,
    )


    semantic_hash_same = (
        FACTUAL_REASONING.semantic_hash()
        ==
        reasoning.semantic_hash()
    )


    surface_hash_same = (
        FACTUAL_REASONING.surface_hash()
        ==
        reasoning.surface_hash()
    )


    if spec.kind == "semantic":

        hash_check = (
            not semantic_hash_same
            and
            not surface_hash_same
        )

    else:

        hash_check = (
            semantic_hash_same
            and
            not surface_hash_same
        )


    valid = bool(
        isolation["valid"]
        and
        controls["controls_pass"]
        and
        hash_check
    )


    print("\n" + "-" * 78)

    print(
        "Condition:",
        spec.name,
    )

    print(
        "Model text:",
        condition.model_task_text(),
    )

    print(
        "Semantic changes:",
        isolation[
            "semantic_changed_fields"
        ],
    )

    print(
        "Surface changes:",
        isolation[
            "surface_changed_fields"
        ],
    )

    print(
        "Pair controls:",
        controls[
            "controls_pass"
        ],
    )

    print(
        "Validation:",
        valid,
    )


    records.append(
        {
            "intervention": {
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
                valid,

            "condition":
                condition.metadata(),
        }
    )


all_valid = all(
    record[
        "validation_pass"
    ]
    for record in records
)


report = {
    "calendar_date":
        "2026-09-26",

    "block":
        2,

    "serialization_version":
        "compact_v2",

    "redesign_reason":
        (
            "Verbose v1 reasoning text saturated the "
            "48-token SmolVLA language sequence and caused "
            "some interventions to become invisible after "
            "tokenization."
        ),

    "factual_condition":
        FACTUAL_CONDITION.metadata(),

    "intervention_records":
        records,

    "aggregate": {
        "num_interventions":
            len(records),

        "all_interventions_valid":
            all_valid,
    },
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


print(
    "\nAll compact interventions valid:",
    all_valid,
)

print(
    "Report:",
    REPORT_PATH,
)


if all_valid:

    print(
        "\nCOMPACT REASONING "
        "INTERFACE PREFLIGHT: PASS"
    )

else:

    print(
        "\nCOMPACT REASONING "
        "INTERFACE PREFLIGHT: FAIL"
    )
