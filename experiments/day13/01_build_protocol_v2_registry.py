"""
September 28 — Block 2.

Build a revised protocol registry from canonical historical conditions.
No model weights, inference, new tokenization, or simulator execution.

Important:
Historical tokenizer evidence is not independent semantic review.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.libero_task0_conditions import (
    FACTUAL_CONDITION,
    FACTUAL_REASONING,
    INSTRUCTION,
    INTERVENTIONS,
)
from src.reasoning.reasoning_state import (
    ReasoningValue,
    apply_intervention,
    compose_reasoning_conditioned_task,
)

DAY11 = ROOT / "outputs/day11"
OUT = ROOT / "outputs/day13"
OUT.mkdir(parents=True, exist_ok=True)

FIELDS = ("q_t", "e_t", "rho_t", "u_t", "g_t")

SURFACE_SPECS = (
    ("surface_q_advance", "q_t", "advance"),
    (
        "surface_u_advance_gripper_open",
        "u_t",
        "advance gripper open",
    ),
    ("surface_g_prepared_grasp", "g_t", "prepared grasp"),
    ("surface_g_ready_gripping", "g_t", "ready gripping"),
    ("surface_g_grasp_ready", "g_t", "grasp ready"),
)

POTENTIAL_CONTRADICTIONS = {
    "target_entity_swap":
        "May conflict with the retained black-bowl instruction.",
    "spatial_relation_reversal":
        "May conflict with the retained target and relation description.",
    "action_intention_reversal":
        "May conflict with the retained instruction and expected state.",
    "gripper_intention_change":
        "May conflict with the unchanged action/expected-state context.",
    "expected_state_change":
        "May conflict with the unchanged approach intention.",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def changed_fields(base, modified, attribute):
    return [
        field
        for field in FIELDS
        if getattr(getattr(base, field), attribute)
        != getattr(getattr(modified, field), attribute)
    ]


def compiled(reasoning):
    return compose_reasoning_conditioned_task(INSTRUCTION, reasoning)


def comparison_dict(records):
    return {
        item["condition_id"]: item
        for item in records
    }


preflight_path = DAY11 / "reasoning_interface_preflight_v2.json"
token_path = DAY11 / "reasoning_tokenization_audit_v2.json"
surface_path = DAY11 / "extended_paraphrase_candidate_audit.json"

preflight = read_json(preflight_path)
token = read_json(token_path)
surface = read_json(surface_path)

assert preflight["aggregate"]["all_interventions_valid"] is True
assert token["aggregate"][
    "all_reasoning_interventions_visible_in_token_sequence"
] is True

factual_tokens = int(surface["factual_active_token_count"])
assert factual_tokens == 45

max_tokens = 48

token_records = comparison_dict(token["records"])
token_comparisons = comparison_dict(token["comparisons_to_factual"])

factual_text = compiled(FACTUAL_REASONING)
assert factual_text == FACTUAL_CONDITION.model_task_text()

records = [
    {
        "id": "factual_reasoning",
        "family": "factual",
        "model_task_text": factual_text,
        "changed_semantic_fields": [],
        "changed_surface_fields": [],
        "active_tokens": factual_tokens,
        "semantic_review": "factual_reference",
        "primary_equivalence_control_approved": False,
    },
    {
        "id": "factual_exact_repeat",
        "family": "reproducibility_control",
        "model_task_text": factual_text,
        "changed_semantic_fields": [],
        "changed_surface_fields": [],
        "active_tokens": factual_tokens,
        "semantic_review": "exact_same_text",
        "primary_equivalence_control_approved": False,
    },
]

assert len(INTERVENTIONS) == 6

for spec in INTERVENTIONS:
    reasoning = apply_intervention(FACTUAL_REASONING, spec)

    semantic_changed = changed_fields(
        FACTUAL_REASONING, reasoning, "concept_id"
    )
    surface_changed = changed_fields(
        FACTUAL_REASONING, reasoning, "text"
    )

    assert spec.name in token_records
    assert spec.name in token_comparisons

    archived = token_records[spec.name]
    comparison = token_comparisons[spec.name]

    active = int(archived["active_token_count"])

    assert active <= max_tokens
    assert comparison["token_sequence_exactly_equal_to_factual"] is False

    raw_changed_count = comparison["changed_token_count"]

    if comparison["same_shape_as_factual"]:
        assert raw_changed_count is not None
        changed_count = int(raw_changed_count)
        assert changed_count > 0
    else:
        # Positionwise token comparisons are undefined across
        # differently shaped token sequences.
        assert raw_changed_count is None
        assert active != factual_tokens
        changed_count = None

    if spec.kind == "semantic":
        assert semantic_changed == [spec.field]
        assert surface_changed == [spec.field]
        assert spec.name in POTENTIAL_CONTRADICTIONS

        family = "atomic_semantic"
        review = "researcher_defined_semantic_edit"

    elif spec.kind == "paraphrase_control":
        assert semantic_changed == []
        assert surface_changed == [spec.field]

        family = "historical_unmatched_paraphrase"
        review = "independent_semantic_review_pending"

        # Original paraphrase was not length-matched to factual text.
        assert active == 46

    else:
        raise AssertionError(
            f"Unexpected historical intervention kind: {spec.kind}"
        )

    records.append({
        "id": spec.name,
        "family": family,
        "field": spec.field,
        "model_task_text": compiled(reasoning),
        "changed_semantic_fields": semantic_changed,
        "changed_surface_fields": surface_changed,
        "active_tokens": active,
        "token_length_matches_factual": active == factual_tokens,
        "archived_changed_token_count": changed_count,
        "semantic_review": review,
        "contradiction_assessment": (
            POTENTIAL_CONTRADICTIONS[spec.name]
            if family == "atomic_semantic"
            else "Meaning-preservation review pending."
        ),
        "primary_equivalence_control_approved": False,
    })

surface_archive = surface["records"]

for condition_id, field, replacement_text in SURFACE_SPECS:
    source_value = getattr(FACTUAL_REASONING, field)

    reasoning = FACTUAL_REASONING.replace_field(
        field,
        ReasoningValue(
            concept_id=source_value.concept_id,
            text=replacement_text,
        ),
    )

    semantic_changed = changed_fields(
        FACTUAL_REASONING, reasoning, "concept_id"
    )
    surface_changed = changed_fields(
        FACTUAL_REASONING, reasoning, "text"
    )

    assert semantic_changed == []
    assert surface_changed == [field]

    matches = [
        item
        for item in surface_archive
        if item["field"] == field
        and item["candidate_text"] == replacement_text
    ]
    assert len(matches) == 1, condition_id

    archived = matches[0]

    assert archived["same_total_token_count_as_factual"] is True
    assert int(archived["active_token_count"]) == factual_tokens
    assert archived["token_sequence_exactly_equal_to_factual"] is False
    assert int(archived["changed_token_count"]) in (1, 2)
    assert archived["model_task_text"] == compiled(reasoning)

    ambiguous = condition_id == "surface_g_ready_gripping"

    records.append({
        "id": condition_id,
        "family": (
            "ambiguous_lexical_probe"
            if ambiguous
            else "provisional_lexical_candidate"
        ),
        "field": field,
        "model_task_text": compiled(reasoning),
        "changed_semantic_fields": semantic_changed,
        "changed_surface_fields": surface_changed,
        "active_tokens": factual_tokens,
        "token_length_matches_factual": True,
        "archived_changed_token_count": int(
            archived["changed_token_count"]
        ),
        "semantic_review": (
            "potentially_meaning_changing"
            if ambiguous
            else "independent_semantic_review_pending"
        ),
        "primary_equivalence_control_approved": False,
    })


identifiers = [record["id"] for record in records]

assert len(records) == 13
assert len(set(identifiers)) == 13

assert sum(
    record["family"] == "atomic_semantic"
    for record in records
) == 5

assert sum(
    record["family"] == "provisional_lexical_candidate"
    for record in records
) == 4

assert sum(
    record["family"] == "ambiguous_lexical_probe"
    for record in records
) == 1

assert all(
    record["active_tokens"] <= max_tokens
    for record in records
)

assert not any(
    record["primary_equivalence_control_approved"]
    for record in records
)

report = {
    "date": "2026-09-28",
    "block": 2,
    "protocol_version": "2.0-historical-registry",
    "status": "historical_registry_structurally_verified",
    "actual_interface": "pi_pretrained(I, C(L, r), epsilon)",
    "new_prompts_generated": 0,
    "new_tokenizer_executions": 0,
    "model_inferences": 0,
    "simulator_actions": 0,
    "tokenizer_limit": max_tokens,
    "factual_active_tokens": factual_tokens,
    "source_fingerprints": {
        str(path.relative_to(ROOT)): file_sha256(path)
        for path in (
            preflight_path,
            token_path,
            surface_path,
            ROOT / "src/reasoning/libero_task0_conditions.py",
            ROOT / "src/reasoning/reasoning_state.py",
        )
    },
    "coherent_coupled_interventions": {
        "status": "not_yet_constructed",
        "scene_validation": "required_before_approval",
        "approved_count": 0,
    },
    "primary_semantically_validated_lexical_controls": 0,
    "conditions": records,
}

output = OUT / "02_protocol_v2_historical_registry.json"
output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)

print("=" * 72)
print("SEPTEMBER 28 — BLOCK 2 HISTORICAL REGISTRY")
print("=" * 72)

for record in records:
    print(
        f"{record['id']:<39} "
        f"{record['family']:<32} "
        f"tokens={record['active_tokens']}"
    )

print()
print("Historical conditions:", len(records))
print("Atomic semantic interventions: 5")
print("Provisional lexical candidates: 4")
print("Ambiguous lexical probes: 1")
print("Approved meaning-preserving controls: 0")
print("Approved coherent coupled interventions: 0")
print("New model inferences: 0")
print("Report:", output.relative_to(ROOT))
print("HISTORICAL PROTOCOL REGISTRY: PASS")
