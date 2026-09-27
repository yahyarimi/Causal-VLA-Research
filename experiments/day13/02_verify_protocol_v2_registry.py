"""
September 28 — Independent historical-registry verification.

No model loading, inference, tokenization, or simulator execution.
Invalid-condition tests operate on temporary in-memory copies.
"""

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs/day13/02_protocol_v2_historical_registry.json"

FIELDS = {"q_t", "e_t", "rho_t", "u_t", "g_t"}

EXPECTED = {
    "factual_reasoning": "factual",
    "factual_exact_repeat": "reproducibility_control",
    "target_entity_swap": "atomic_semantic",
    "spatial_relation_reversal": "atomic_semantic",
    "action_intention_reversal": "atomic_semantic",
    "gripper_intention_change": "atomic_semantic",
    "expected_state_change": "atomic_semantic",
    "subtask_paraphrase_control": "historical_unmatched_paraphrase",
    "surface_q_advance": "provisional_lexical_candidate",
    "surface_u_advance_gripper_open": "provisional_lexical_candidate",
    "surface_g_prepared_grasp": "provisional_lexical_candidate",
    "surface_g_ready_gripping": "ambiguous_lexical_probe",
    "surface_g_grasp_ready": "provisional_lexical_candidate",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_record(record):
    identifier = record["id"]
    family = record["family"]

    semantic = record["changed_semantic_fields"]
    surface = record["changed_surface_fields"]

    require(isinstance(semantic, list), identifier + ": semantic fields")
    require(isinstance(surface, list), identifier + ": surface fields")

    require(
        len(semantic) == len(set(semantic))
        and len(surface) == len(set(surface)),
        identifier + ": duplicate changed fields",
    )

    require(
        set(semantic).issubset(FIELDS)
        and set(surface).issubset(FIELDS),
        identifier + ": unknown reasoning field",
    )

    require(
        isinstance(record["model_task_text"], str)
        and bool(record["model_task_text"].strip()),
        identifier + ": missing model text",
    )

    tokens = record["active_tokens"]

    require(
        isinstance(tokens, int) and 0 < tokens <= 48,
        identifier + ": invalid or truncated token count",
    )

    approved = record["primary_equivalence_control_approved"]

    if family in ("factual", "reproducibility_control"):
        require(
            not semantic and not surface and tokens == 45,
            identifier + ": factual control has changed fields",
        )
        require(not approved, identifier + ": invalid approval")

    elif family == "atomic_semantic":
        require(
            len(semantic) == 1
            and semantic == surface
            and semantic == [record["field"]],
            identifier + ": atomic edit must change one declared field",
        )

        require(
            bool(record.get("contradiction_assessment")),
            identifier + ": missing contradiction assessment",
        )

        require(not approved, identifier + ": invalid approval")

    elif family == "historical_unmatched_paraphrase":
        require(
            not semantic and surface == ["q_t"] and tokens == 46,
            identifier + ": original paraphrase mismatch",
        )

        require(not approved, identifier + ": unreviewed paraphrase approved")

    elif family == "provisional_lexical_candidate":
        require(
            not semantic
            and surface == [record["field"]]
            and tokens == 45,
            identifier + ": invalid provisional lexical candidate",
        )

        require(
            record["semantic_review"]
            == "independent_semantic_review_pending",
            identifier + ": unexpected semantic-review status",
        )

        require(not approved, identifier + ": unreviewed lexical approval")

    elif family == "ambiguous_lexical_probe":
        require(
            not semantic
            and surface == [record["field"]]
            and tokens == 45,
            identifier + ": invalid ambiguous probe",
        )

        require(
            record["semantic_review"] == "potentially_meaning_changing",
            identifier + ": missing ambiguity flag",
        )

        require(not approved, identifier + ": ambiguous control approved")

    else:
        raise ValueError(identifier + ": unsupported historical family")


def validate_report(report):
    require(
        report["protocol_version"] == "2.0-historical-registry",
        "Unexpected registry version",
    )

    require(
        report["new_prompts_generated"] == 0
        and report["new_tokenizer_executions"] == 0
        and report["model_inferences"] == 0
        and report["simulator_actions"] == 0,
        "Historical registry incorrectly claims new execution",
    )

    require(
        report["tokenizer_limit"] == 48
        and report["factual_active_tokens"] == 45,
        "Unexpected tokenizer reference",
    )

    records = report["conditions"]
    ids = [record["id"] for record in records]

    require(len(ids) == len(set(ids)), "Duplicate condition identifiers")
    require(len(ids) == 13, "Incorrect historical condition count")
    require(set(ids) == set(EXPECTED), "Historical condition coverage mismatch")

    by_id = {record["id"]: record for record in records}

    for identifier, expected_family in EXPECTED.items():
        record = by_id[identifier]

        require(
            record["family"] == expected_family,
            identifier + ": unexpected condition family",
        )

        validate_record(record)

    require(
        by_id["factual_reasoning"]["model_task_text"]
        == by_id["factual_exact_repeat"]["model_task_text"],
        "Exact-repeat control differs from factual text",
    )

    require(
        report["primary_semantically_validated_lexical_controls"] == 0,
        "Unverified lexical control promoted to validated",
    )

    require(
        report["coherent_coupled_interventions"]["approved_count"] == 0,
        "Unverified coherent intervention promoted to approved",
    )

    for relative_path, expected_hash in report["source_fingerprints"].items():
        path = ROOT / relative_path

        require(path.is_file(), "Missing source: " + relative_path)

        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        require(
            actual_hash == expected_hash,
            "Source fingerprint mismatch: " + relative_path,
        )


def validate_coherent_candidate(candidate):
    """Preliminary admission gate, not proof of scene validity."""

    require(
        candidate["family"] == "coherent_coupled",
        "Not a coupled intervention",
    )

    changed = candidate["changed_semantic_fields"]

    require(
        isinstance(changed, list)
        and len(changed) >= 2
        and len(changed) == len(set(changed))
        and set(changed).issubset(FIELDS),
        "Coherent candidate needs multiple explicit changed fields",
    )

    require(
        candidate.get("language_coherence_review")
        == "independently_verified",
        "Missing independent language-coherence review",
    )

    require(
        candidate.get("scene_validation")
        == "independently_verified",
        "Missing independent scene validation",
    )

    require(
        bool(candidate.get("scene_validation_evidence")),
        "Missing scene-validation evidence reference",
    )


def expected_rejection(name, payload, validator=validate_report):
    try:
        validator(payload)
    except ValueError as error:
        print(f"PASS rejected {name}: {error}")
        return

    raise AssertionError(f"INVALID INPUT ACCEPTED: {name}")


original = json.loads(REPORT.read_text(encoding="utf-8"))

print("=" * 72)
print("SEPTEMBER 28 — INDEPENDENT PROTOCOL VERIFICATION")
print("=" * 72)

validate_report(original)
print("PASS: original 13-condition historical registry")

# All mutations below affect copies, never the archived JSON.
duplicate = copy.deepcopy(original)
duplicate["conditions"][1]["id"] = "factual_reasoning"
expected_rejection("duplicate condition ID", duplicate)

multi_atomic = copy.deepcopy(original)
record = next(
    item for item in multi_atomic["conditions"]
    if item["id"] == "target_entity_swap"
)
record["changed_semantic_fields"] = ["e_t", "rho_t"]
expected_rejection("multi-field edit mislabeled atomic", multi_atomic)

premature_approval = copy.deepcopy(original)
record = next(
    item for item in premature_approval["conditions"]
    if item["id"] == "surface_g_prepared_grasp"
)
record["primary_equivalence_control_approved"] = True
expected_rejection("unreviewed lexical control approved", premature_approval)

ambiguous_approval = copy.deepcopy(original)
record = next(
    item for item in ambiguous_approval["conditions"]
    if item["id"] == "surface_g_ready_gripping"
)
record["primary_equivalence_control_approved"] = True
expected_rejection("ambiguous lexical probe approved", ambiguous_approval)

overflow = copy.deepcopy(original)
overflow["conditions"][0]["active_tokens"] = 49
expected_rejection("token count exceeds model limit", overflow)

changed_source = copy.deepcopy(original)
first_source = next(iter(changed_source["source_fingerprints"]))
changed_source["source_fingerprints"][first_source] = "0" * 64
expected_rejection("source fingerprint mismatch", changed_source)

unverified_coherent = {
    "family": "coherent_coupled",
    "changed_semantic_fields": ["e_t", "rho_t"],
    "language_coherence_review": "pending",
    "scene_validation": "pending",
    "scene_validation_evidence": None,
}
expected_rejection(
    "coherent candidate without independent review",
    unverified_coherent,
    validate_coherent_candidate,
)

print()
print("Historical registry: PASS")
print("Negative/rejection tests: 7/7 PASS")
print("Independent semantic approvals: 0")
print("Coherent intervention approvals: 0")
print("No inference or simulator execution performed")
print("INDEPENDENT PROTOCOL VERIFICATION: PASS")
