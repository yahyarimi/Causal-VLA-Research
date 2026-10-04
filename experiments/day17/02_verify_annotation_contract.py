"""
Day 17 Block 1 — Independent Annotation Contract Verification

Scheduled research date: 2026-10-02
Actual catch-up date: 2026-10-05

Standards validation, provenance verification, structural
and temporal checks, and deliberate in-memory corruption.

No inference, training, simulator execution or real labels.
"""

import copy
import hashlib
import json
import subprocess
from pathlib import Path

from jsonschema import (
    Draft202012Validator,
    ValidationError,
    SchemaError,
)


ROOT = Path(__file__).resolve().parents[2]

SCHEMA_PATH = (
    "schemas/reasoning/day17_annotation_v1.schema.json"
)

FIXTURE_PATH = (
    "examples/day17/synthetic_annotation_fixture_v1.json"
)

GUIDE_PATH = (
    "notes/day17_block1_annotation_guidelines.md"
)

MANIFEST_PATH = (
    "outputs/day17/01_annotation_contract_manifest.json"
)

SOURCE_PATHS = {
    "src/reasoning/learned_state_adapter.py",
    "src/reasoning/fixed_probe_adapter.py",
    "notes/day16_block3_adapter_training_protocol.md",
    "papers/paper1/methodology_draft_2026-09-30.md",
    "reports/midterm/2026-10-01_catchup_research_sections.md",
    "outputs/day16/10_catchup_closure_manifest.json",
}

FIELDS = {"q", "e", "rho", "u", "g"}

GATES = {
    "G1_field_semantics",
    "G2_ground_truth_annotations",
    "G3_leakage_safe_splits",
    "G4_native_training_loss",
    "G5_parameter_isolation",
    "G6_controls_and_metrics",
    "G7_compute_and_safety",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def file_hash(relative):
    return hashlib.sha256(
        (ROOT / relative).read_bytes()
    ).hexdigest()


def load(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def read(relative):
    return (ROOT / relative).read_text(
        encoding="utf-8"
    )


print("=" * 72)
print("DAY 17 BLOCK 1 — INDEPENDENT ANNOTATION VERIFICATION")
print("=" * 72)

# -------------------------------------------------------
# 1. Repository starting state.
# -------------------------------------------------------

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Unexpected Git branch",
)

require(
    git("rev-parse", "--short", "HEAD")
    .decode().strip() == "8fe37d0",
    "Unexpected starting commit",
)

require(
    git("rev-parse", "--short", "origin/main")
    .decode().strip() == "8fe37d0",
    "Local and remote-tracking checkpoints differ",
)

require(
    subprocess.run(
        ["git", "diff", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected tracked changes",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected staged changes",
)

allowed_untracked = {
    "experiments/day17/01_generate_annotation_contract.py",
    "experiments/day17/02_verify_annotation_contract.py",
    "outputs/day17/01_annotation_contract_generation.txt",
    "outputs/day17/01_annotation_contract_manifest.json",
    "outputs/day17/02_annotation_contract_verification.txt",
    SCHEMA_PATH,
    FIXTURE_PATH,
    GUIDE_PATH,
}

untracked = {
    value.decode()
    for value in git(
        "ls-files", "--others",
        "--exclude-standard", "-z"
    ).split(b"\0")
    if value
}

require(
    untracked <= allowed_untracked,
    "Unexpected untracked files: "
    + repr(sorted(untracked - allowed_untracked)),
)

print("PASS: clean committed research baseline")
print("PASS: Block 1 working files isolated")

# -------------------------------------------------------
# 2. Read the evidence and contract.
# -------------------------------------------------------

manifest = load(MANIFEST_PATH)
schema = load(SCHEMA_PATH)
fixture = load(FIXTURE_PATH)
closure = load(
    "outputs/day16/10_catchup_closure_manifest.json"
)

def validate_manifest(candidate):

    require(
        candidate["schema_version"]
        == "day17_block1_contract_manifest_v1",
        "Incorrect contract manifest version",
    )

    require(
        candidate["scheduled_research_date"]
        == "2026-10-02"
        and candidate["actual_preparation_date"]
        == "2026-10-05",
        "Incorrect catch-up chronology",
    )

    require(
        candidate["starting_commit"] == "8fe37d0",
        "Incorrect contract starting checkpoint",
    )

    require(
        candidate["reasoning_fields"]
        == ["q", "e", "rho", "u", "g"],
        "Incorrect five-field representation",
    )

    require(
        candidate["gripper_intention_in_u"] is True,
        "Gripper intention moved outside u",
    )

    require(
        candidate["vocabulary_status"]
        == "proposed_unreviewed",
        "Vocabulary promoted without review",
    )

    for key, expected_path in (
        ("schema_path", SCHEMA_PATH),
        ("fixture_path", FIXTURE_PATH),
        ("guidelines_path", GUIDE_PATH),
    ):
        require(
            candidate[key] == expected_path,
            "Unexpected deliverable location: " + key,
        )

    for path_key, hash_key in (
        ("schema_path", "schema_sha256"),
        ("fixture_path", "fixture_sha256"),
        ("guidelines_path", "guidelines_sha256"),
    ):
        require(
            file_hash(candidate[path_key])
            == candidate[hash_key],
            "Deliverable fingerprint mismatch: " + path_key,
        )

    sources = candidate["source_file_sha256"]

    require(
        set(sources) == SOURCE_PATHS,
        "Missing or unexpected research sources",
    )

    for name, expected in sources.items():
        require(
            file_hash(name) == expected,
            "Research-source fingerprint mismatch: " + name,
        )

    require(
        candidate["fixture_is_synthetic"] is True,
        "Synthetic fixture misrepresented",
    )

    for key in (
        "real_annotations_reviewed",
        "real_annotations_accepted",
        "additional_model_inferences",
        "additional_adapter_training_steps",
        "additional_simulator_actions",
    ):
        require(
            type(candidate[key]) is int
            and candidate[key] == 0,
            "Unsupported activity count: " + key,
        )

    require(
        candidate["g1_verified"] is False,
        "G1 incorrectly marked verified",
    )

    require(
        candidate["g2_verified"] is False,
        "G2 incorrectly marked verified",
    )

    require(
        candidate["independent_verification_completed"]
        is False,
        "Generation-stage manifest rewritten as a later review",
    )

    gates = candidate["training_readiness_gates"]

    require(
        set(gates) == GATES,
        "Incorrect readiness-gate names",
    )

    require(
        all(state == "unverified"
            for state in gates.values()),
        "Training readiness claimed without evidence",
    )


validate_manifest(manifest)

require(
    manifest["training_readiness_gates"]
    == closure["training_readiness_gates"],
    "Day 16 readiness boundaries changed",
)

form_path = closure["original_form_path"]

require(
    file_hash(form_path)
    == closure["original_form_sha256"],
    "Original UESTC Word form changed",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", form_path],
        cwd=ROOT,
    ).returncode == 0,
    "Original university form is no longer ignored",
)

require(
    form_path.encode()
    not in git("ls-files", "-z").split(b"\0"),
    "Original university form is tracked",
)

print("PASS: six research-source fingerprints")
print("PASS: contract deliverable fingerprints")
print("PASS: original UESTC form unchanged")

# -------------------------------------------------------
# 3. JSON Schema Draft 2020-12 validation.
# -------------------------------------------------------

require(
    schema["$schema"]
    == "https://json-schema.org/draft/2020-12/schema",
    "Unexpected JSON Schema draft",
)

Draft202012Validator.check_schema(schema)

validator = Draft202012Validator(schema)
validator.validate(fixture)

require(
    set(schema["$defs"]["reasoning"]["properties"])
    == FIELDS,
    "Incorrect reasoning-schema fields",
)

require(
    set(schema["$defs"]["u"]["properties"])
    == {"motion", "gripper_intention", "evidence_refs"},
    "Incorrect gripper-intention placement",
)

require(
    schema["$defs"]["reasoning"][
        "additionalProperties"
    ] is False,
    "Uncontrolled reasoning fields allowed",
)

print("PASS: valid JSON Schema Draft 2020-12")
print("PASS: synthetic fixture passes standards validation")
print("PASS: exactly five reasoning fields")

# -------------------------------------------------------
# 4. Independent annotation-integrity validator.
# -------------------------------------------------------

def validate_record(record):
    """Structural rules, not semantic ground-truth proof."""

    validator.validate(record)

    context = record["context"]
    reasoning = record["reasoning"]
    provenance = record["provenance"]

    require(
        set(reasoning) == FIELDS,
        "Reasoning must have exactly five fields",
    )

    now = context["time_index"]
    entities = context["entity_ids"]

    evidence = context["evidence"]
    evidence_by_id = {}

    for item in evidence:

        identifier = item["id"]

        require(
            identifier not in evidence_by_id,
            "Duplicate evidence identifier",
        )

        require(
            item["time_index"] <= now,
            "Future observation used as current evidence",
        )

        evidence_by_id[identifier] = item

    require(
        any(x["kind"] == "instruction" for x in evidence),
        "No instruction evidence available",
    )

    for field in FIELDS:

        refs = reasoning[field]["evidence_refs"]

        require(
            all(identifier in evidence_by_id
                for identifier in refs),
            "Unknown evidence reference in " + field,
        )

        require(
            all(
                evidence_by_id[identifier]["time_index"]
                <= now
                for identifier in refs
            ),
            "Future evidence reference in " + field,
        )

    def has_kind(field, kinds):
        return any(
            evidence_by_id[identifier]["kind"] in kinds
            for identifier
            in reasoning[field]["evidence_refs"]
        )

    # Task-stage and intended-outcome evidence.
    require(
        has_kind("q", {"instruction", "history"}),
        "Task stage lacks instruction/history evidence",
    )

    require(
        has_kind("u", {"instruction", "history"}),
        "Action intention lacks instruction/history evidence",
    )

    require(
        has_kind("g", {"instruction", "history"}),
        "Expected outcome lacks instruction/history evidence",
    )

    # The target must exist within the current scene
    # inventory and have observation/history evidence.
    target = reasoning["e"]["entity_id"]

    if target is not None:
        require(
            target in entities,
            "Target not present in scene inventory",
        )

        require(
            has_kind(
                "e", {"rgb_observation", "history"}
            ),
            "Target lacks visual/history evidence",
        )

    # Spatial relations must have coherent reference IDs.
    relation = reasoning["rho"]["relation"]

    reference = reasoning["rho"][
        "reference_entity_id"
    ]

    if relation in ("none", "unknown"):

        require(
            reference is None,
            "Unknown/none relation cannot name a reference",
        )

    else:
        require(
            reference is not None,
            "Spatial relation requires reference entity",
        )

        require(
            reference in entities,
            "Spatial reference absent from scene",
        )

        require(
            target is not None,
            "Spatial relation has no target entity",
        )

        require(
            target != reference,
            "Target compared spatially with itself",
        )

        require(
            has_kind(
                "rho", {"rgb_observation", "history"}
            ),
            "Spatial relationship lacks visual/history evidence",
        )

    # Minimal explicit intention compatibility.
    # Other task-stage correspondences require expert review.
    motion = reasoning["u"]["motion"]

    gripper = reasoning["u"][
        "gripper_intention"
    ]

    if motion == "grasp":
        require(
            gripper == "close",
            "Grasp intention must specify gripper close",
        )

    if motion == "release":
        require(
            gripper == "open",
            "Release intention must specify gripper open",
        )

    # The current v1 contract cannot establish genuine
    # reviewer adjudication or validate actual labels.
    source_kind = provenance["source_kind"]
    dataset_id = context["dataset_id"]

    if source_kind == "synthetic_fixture":
        require(
            dataset_id == "synthetic_fixture",
            "Synthetic example disguised as dataset annotation",
        )

    if dataset_id == "synthetic_fixture":
        require(
            source_kind == "synthetic_fixture",
            "Synthetic fixture incorrectly attributed to real source",
        )

    status = provenance["review_status"]
    reviewer = provenance["reviewer_id"]
    decision = provenance["review_decision"]

    require(
        status != "accepted",
        "Accepted status requires an external adjudication "
        "mechanism not implemented in v1",
    )

    if status in ("draft", "needs_review"):
        require(
            reviewer is None and decision is None,
            "Unreviewed label contains fabricated review metadata",
        )

    if status == "rejected":
        require(
            reviewer is not None
            and decision == "rejected",
            "Rejected annotation lacks consistent review metadata",
        )

    return True


validate_record(fixture)

# A few additional allowable synthetic records.
positive_cases = []

case = copy.deepcopy(fixture)
case["reasoning"]["rho"]["relation"] = "unknown"
case["reasoning"]["rho"]["reference_entity_id"] = None
positive_cases.append(
    ("unknown spatial relation", case)
)

case = copy.deepcopy(fixture)
case["reasoning"]["e"]["entity_id"] = None
case["reasoning"]["rho"]["relation"] = "unknown"
case["reasoning"]["rho"]["reference_entity_id"] = None
case["reasoning"]["q"]["label"] = "unknown"
case["reasoning"]["u"]["motion"] = "unknown"
case["reasoning"]["g"]["expected_state"] = "unknown"
positive_cases.append(
    ("explicit uncertainty", case)
)

case = copy.deepcopy(fixture)
case["reasoning"]["u"]["motion"] = "grasp"
case["reasoning"]["u"]["gripper_intention"] = "close"
case["reasoning"]["q"]["label"] = "grasp"
case["reasoning"]["g"]["expected_state"] = "object_held"
positive_cases.append(
    ("synthetic grasp intention", case)
)

case = copy.deepcopy(fixture)
case["reasoning"]["u"]["motion"] = "release"
case["reasoning"]["u"]["gripper_intention"] = "open"
case["reasoning"]["q"]["label"] = "place"
case["reasoning"]["g"]["expected_state"] = "object_released"
positive_cases.append(
    ("synthetic release intention", case)
)

for label, candidate in positive_cases:
    validate_record(candidate)
    print("PASS allowable synthetic case:", label)

print("PASS: 1 original and 4 additional synthetic cases")

# -------------------------------------------------------
# 5. Deliberate corruption: annotation records.
# -------------------------------------------------------

negative_cases = []


def corrupt(label, mutation):
    candidate = copy.deepcopy(fixture)
    mutation(candidate)
    negative_cases.append(
        (label, candidate)
    )


corrupt(
    "missing version",
    lambda d: d.pop("schema_version"),
)

corrupt(
    "incorrect schema version",
    lambda d: d.update(schema_version="invalid"),
)

corrupt(
    "unexpected top-level field",
    lambda d: d.update(fabricated_field=1),
)

corrupt(
    "missing reasoning field",
    lambda d: d["reasoning"].pop("q"),
)

corrupt(
    "invented sixth gripper field",
    lambda d: d["reasoning"].update(
        gripper="open"
    ),
)

corrupt(
    "unsupported task-stage label",
    lambda d: d["reasoning"]["q"].update(
        label="teleport"
    ),
)

corrupt(
    "unsupported spatial relation",
    lambda d: d["reasoning"]["rho"].update(
        relation="through_wall"
    ),
)

corrupt(
    "unsupported action intention",
    lambda d: d["reasoning"]["u"].update(
        motion="fly"
    ),
)

corrupt(
    "unsupported gripper intention",
    lambda d: d["reasoning"]["u"].update(
        gripper_intention="telekinesis"
    ),
)

corrupt(
    "unsupported expected state",
    lambda d: d["reasoning"]["g"].update(
        expected_state="already_succeeded"
    ),
)

corrupt(
    "negative current timestep",
    lambda d: d["context"].update(
        time_index=-1
    ),
)

corrupt(
    "boolean timestep",
    lambda d: d["context"].update(
        time_index=True
    ),
)

corrupt(
    "duplicate entity identifier",
    lambda d: d["context"]["entity_ids"].append(
        "object_alpha"
    ),
)

corrupt(
    "duplicate evidence identifier",
    lambda d: d["context"]["evidence"][2].update(
        id="front_rgb_t2"
    ),
)

corrupt(
    "future visual evidence",
    lambda d: d["context"]["evidence"][1].update(
        time_index=3
    ),
)

corrupt(
    "unknown evidence reference",
    lambda d: d["reasoning"]["e"].update(
        evidence_refs=["nonexistent_visual"]
    ),
)

corrupt(
    "duplicate field evidence reference",
    lambda d: d["reasoning"]["q"].update(
        evidence_refs=[
            "instruction_t0", "instruction_t0"
        ]
    ),
)

corrupt(
    "target absent from scene",
    lambda d: d["reasoning"]["e"].update(
        entity_id="object_gamma"
    ),
)

corrupt(
    "spatial reference absent from scene",
    lambda d: d["reasoning"]["rho"].update(
        reference_entity_id="object_gamma"
    ),
)

corrupt(
    "spatial target equals reference",
    lambda d: d["reasoning"]["rho"].update(
        reference_entity_id="object_alpha"
    ),
)

corrupt(
    "directional relation lacks reference",
    lambda d: d["reasoning"]["rho"].update(
        reference_entity_id=None
    ),
)

corrupt(
    "unknown relation has reference",
    lambda d: d["reasoning"]["rho"].update(
        relation="unknown"
    ),
)

corrupt(
    "none relation has reference",
    lambda d: d["reasoning"]["rho"].update(
        relation="none"
    ),
)

corrupt(
    "spatial relation has no target",
    lambda d: d["reasoning"]["e"].update(
        entity_id=None
    ),
)

corrupt(
    "target without perception evidence",
    lambda d: d["reasoning"]["e"].update(
        evidence_refs=["instruction_t0"]
    ),
)

corrupt(
    "subtask without instruction/history",
    lambda d: d["reasoning"]["q"].update(
        evidence_refs=["front_rgb_t2"]
    ),
)

corrupt(
    "action intention without instruction/history",
    lambda d: d["reasoning"]["u"].update(
        evidence_refs=["robot_state_t2"]
    ),
)

corrupt(
    "expected outcome without instruction/history",
    lambda d: d["reasoning"]["g"].update(
        evidence_refs=["front_rgb_t2"]
    ),
)

corrupt(
    "grasp intention with open gripper",
    lambda d: d["reasoning"]["u"].update(
        motion="grasp",
        gripper_intention="open"
    ),
)

corrupt(
    "release intention with closed gripper",
    lambda d: d["reasoning"]["u"].update(
        motion="release",
        gripper_intention="close"
    ),
)

corrupt(
    "synthetic fixture claimed as human-labelled",
    lambda d: d["provenance"].update(
        source_kind="human"
    ),
)

corrupt(
    "synthetic labels presented as real dataset",
    lambda d: d["context"].update(
        dataset_id="libero_training"
    ),
)

corrupt(
    "fabricated accepted review",
    lambda d: d["provenance"].update(
        review_status="accepted",
        reviewer_id="reviewer_fake",
        review_decision="accepted"
    ),
)

corrupt(
    "fake reviewer on draft",
    lambda d: d["provenance"].update(
        reviewer_id="reviewer_fake"
    ),
)

corrupt(
    "fake decision on draft",
    lambda d: d["provenance"].update(
        review_decision="accepted"
    ),
)

corrupt(
    "future-information flag",
    lambda d: d["provenance"].update(
        uses_future_information=True
    ),
)

corrupt(
    "unsupported vocabulary version",
    lambda d: d["provenance"].update(
        vocabulary_version="unreviewed_v999"
    ),
)

corrupt(
    "missing available instruction",
    lambda d: d["context"]["evidence"][0].update(
        kind="history"
    ),
)

for label, candidate in negative_cases:

    try:
        validate_record(candidate)

    except (ValidationError, SchemaError, ValueError):
        print("PASS rejected:", label)

    else:
        raise AssertionError(
            "INVALID ANNOTATION ACCEPTED: " + label
        )

# -------------------------------------------------------
# 6. Deliberate corruption: provenance manifest.
# -------------------------------------------------------

manifest_negative_cases = []


def corrupt_manifest(label, mutation):
    candidate = copy.deepcopy(manifest)
    mutation(candidate)
    manifest_negative_cases.append(
        (label, candidate)
    )


corrupt_manifest(
    "incorrect original commit",
    lambda m: m.update(starting_commit="0000000"),
)

corrupt_manifest(
    "backdated preparation",
    lambda m: m.update(
        actual_preparation_date="2026-10-02"
    ),
)

corrupt_manifest(
    "incorrect schema fingerprint",
    lambda m: m.update(schema_sha256="0" * 64),
)

corrupt_manifest(
    "missing historical source",
    lambda m: m["source_file_sha256"].pop(
        "src/reasoning/learned_state_adapter.py"
    ),
)

corrupt_manifest(
    "fabricated accepted annotations",
    lambda m: m.update(
        real_annotations_accepted=12
    ),
)

corrupt_manifest(
    "fabricated reviewed annotations",
    lambda m: m.update(
        real_annotations_reviewed=12
    ),
)

corrupt_manifest(
    "fabricated verified semantics",
    lambda m: m.update(g1_verified=True),
)

corrupt_manifest(
    "fabricated verified ground truth",
    lambda m: m.update(g2_verified=True),
)

corrupt_manifest(
    "invented sixth reasoning field",
    lambda m: m["reasoning_fields"].append(
        "gripper"
    ),
)

corrupt_manifest(
    "wrong gripper placement",
    lambda m: m.update(
        gripper_intention_in_u=False
    ),
)

corrupt_manifest(
    "premature training authorization",
    lambda m: m["training_readiness_gates"].update(
        G4_native_training_loss="verified"
    ),
)

corrupt_manifest(
    "fabricated model inferences",
    lambda m: m.update(
        additional_model_inferences=10
    ),
)

corrupt_manifest(
    "fabricated training steps",
    lambda m: m.update(
        additional_adapter_training_steps=100
    ),
)

corrupt_manifest(
    "fabricated simulator actions",
    lambda m: m.update(
        additional_simulator_actions=100
    ),
)

corrupt_manifest(
    "premature independent verification claim",
    lambda m: m.update(
        independent_verification_completed=True
    ),
)

for label, candidate in manifest_negative_cases:

    try:
        validate_manifest(candidate)

    except (ValueError, KeyError, TypeError):
        print("PASS rejected provenance:", label)

    else:
        raise AssertionError(
            "INVALID PROVENANCE ACCEPTED: " + label
        )

# -------------------------------------------------------
# 7. Final read-only verification.
# -------------------------------------------------------

validate_record(fixture)
validate_manifest(manifest)

require(
    file_hash(form_path)
    == closure["original_form_sha256"],
    "University document changed during verification",
)

require(
    all(
        file_hash(name) == expected
        for name, expected
        in manifest["source_file_sha256"].items()
    ),
    "Research source changed during verification",
)

total = (
    len(negative_cases)
    + len(manifest_negative_cases)
)

print()
print("Standards-level JSON Schema: PASS")
print("Original synthetic fixture: PASS")
print("Additional positive synthetic cases: 4/4 PASS")
print("Research-source fingerprints: 6/6 PASS")
print(
    "Negative tests:",
    f"{total}/{total} PASS",
)
print("Real accepted annotation records: 0")
print("Training-readiness gates: 7/7 UNVERIFIED")
print("Additional inference/training/simulator actions: 0")
print("Original UESTC Word form: unchanged")
print("DAY 17 BLOCK 1 INDEPENDENT VERIFICATION: PASS")
