"""
Day 17 Block 1 — Proposed annotation contract.

Scheduled: 2026-10-02
Actual catch-up: 2026-10-05

Design-only: no real dataset annotation,
model inference, training or simulation.
"""

from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

SCHEMA_PATH = Path(
    "schemas/reasoning/day17_annotation_v1.schema.json"
)

FIXTURE_PATH = Path(
    "examples/day17/synthetic_annotation_fixture_v1.json"
)

GUIDE_PATH = Path(
    "notes/day17_block1_annotation_guidelines.md"
)

MANIFEST_PATH = Path(
    "outputs/day17/01_annotation_contract_manifest.json"
)

SOURCE_PATHS = [
    "src/reasoning/learned_state_adapter.py",
    "src/reasoning/fixed_probe_adapter.py",
    "notes/day16_block3_adapter_training_protocol.md",
    "papers/paper1/methodology_draft_2026-09-30.md",
    "reports/midterm/2026-10-01_catchup_research_sections.md",
    "outputs/day16/10_catchup_closure_manifest.json",
]

FIELDS = ["q", "e", "rho", "u", "g"]

VOCABULARY = {
    "q": [
        "approach", "align", "grasp", "transport",
        "place", "verify", "unknown"
    ],
    "rho": [
        "left_of", "right_of", "above", "below",
        "on_top_of", "inside", "near", "aligned_with",
        "none", "unknown"
    ],
    "u_motion": [
        "approach", "retreat", "align", "grasp",
        "lift", "transport", "place", "release",
        "hold", "unknown"
    ],
    "u_gripper": [
        "open", "close", "maintain", "unknown"
    ],
    "g": [
        "closer_to_target", "aligned_with_target",
        "object_held", "object_moved",
        "object_placed", "object_released",
        "unchanged", "unknown"
    ],
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(
        (ROOT / path).read_text(encoding="utf-8")
    )


def emit(path, content):
    destination = ROOT / path
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        require(
            destination.read_text(encoding="utf-8")
            == content,
            f"Existing file differs: {path}",
        )
        print("Existing output verified:", path)
    else:
        destination.write_text(content, encoding="utf-8")
        print("Created:", path)


def json_text(obj):
    return json.dumps(
        obj, indent=2, ensure_ascii=False
    ) + "\n"


def obj(properties):
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


def ref(name):
    return {"$ref": f"#/$defs/{name}"}


print("=" * 72)
print("DAY 17 BLOCK 1 — ANNOTATION CONTRACT GENERATION")
print("=" * 72)

# --------------------------------------------------
# 1. Protect the repository.
# --------------------------------------------------

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Unexpected branch",
)

require(
    git("rev-parse", "--short", "HEAD").decode().strip()
    == "8fe37d0",
    "Unexpected starting checkpoint",
)

require(
    git("rev-parse", "--short", "origin/main")
    .decode().strip() == "8fe37d0",
    "Remote-tracking checkpoint mismatch",
)

allowed = {
    "?? experiments/day17/01_generate_annotation_contract.py",
    "?? outputs/day17/01_annotation_contract_generation.txt",
    "?? outputs/day17/01_annotation_contract_manifest.json",
    "?? schemas/reasoning/day17_annotation_v1.schema.json",
    "?? examples/day17/synthetic_annotation_fixture_v1.json",
    "?? notes/day17_block1_annotation_guidelines.md",
}

changes = {
    x.decode()
    for x in git(
        "status", "--porcelain=v1",
        "--untracked-files=all", "-z"
    ).split(b"\0")
    if x
}

require(
    changes <= allowed,
    "Unexpected repository changes: "
    + repr(sorted(changes - allowed)),
)

print("PASS: correct starting checkpoint")

# --------------------------------------------------
# 2. Confirm existing research evidence.
# --------------------------------------------------

source_hashes = {}

for relative in SOURCE_PATHS:
    path = ROOT / relative
    require(path.is_file(), "Missing source: " + relative)
    source_hashes[relative] = sha(path)

closure = load(
    "outputs/day16/10_catchup_closure_manifest.json"
)

require(
    closure["reasoning_fields"] == FIELDS,
    "Historical reasoning schema differs",
)

require(
    closure["gripper_intention_in_u"] is True,
    "Gripper intention placement differs",
)

require(
    len(closure["training_readiness_gates"]) == 7
    and all(
        x == "unverified"
        for x in closure["training_readiness_gates"].values()
    ),
    "Unexpected verified readiness gate",
)

original_form = ROOT / closure["original_form_path"]

require(
    sha(original_form)
    == closure["original_form_sha256"],
    "Original university form changed",
)

print("PASS: 6/6 source fingerprints recorded")
print("PASS: five existing reasoning fields preserved")

# --------------------------------------------------
# 3. Build a machine-readable JSON Schema.
# --------------------------------------------------

identifier = {
    "type": "string",
    "pattern": "^[A-Za-z0-9][A-Za-z0-9_.:-]*$",
}

nullable_identifier = {
    "anyOf": [
        ref("identifier"),
        {"type": "null"}
    ]
}

evidence_refs = {
    "type": "array",
    "minItems": 1,
    "uniqueItems": True,
    "items": ref("identifier"),
}

schema = {
    "$schema": (
        "https://json-schema.org/draft/2020-12/schema"
    ),
    "$id": (
        "https://example.org/causal-vla/"
        "day17_annotation_v1.schema.json"
    ),
    "title": (
        "Proposed Five-Field VLA Reasoning Annotation"
    ),
    "description": (
        "Research-stage annotation contract. "
        "Structural validity does not establish "
        "semantic correctness or model training readiness."
    ),
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version", "record_id",
        "context", "reasoning", "provenance"
    ],
    "properties": {
        "schema_version": {
            "const": "day17_five_field_v1"
        },
        "record_id": ref("identifier"),
        "context": ref("context"),
        "reasoning": ref("reasoning"),
        "provenance": ref("provenance"),
    },
    "$defs": {
        "identifier": identifier,
        "evidence_refs": evidence_refs,
        "evidence": obj({
            "id": ref("identifier"),
            "kind": {
                "enum": [
                    "instruction",
                    "rgb_observation",
                    "robot_state",
                    "history"
                ]
            },
            "time_index": {
                "type": "integer",
                "minimum": 0
            }
        }),
        "context": obj({
            "dataset_id": ref("identifier"),
            "episode_id": ref("identifier"),
            "time_index": {
                "type": "integer",
                "minimum": 0
            },
            "entity_ids": {
                "type": "array",
                "uniqueItems": True,
                "items": ref("identifier")
            },
            "evidence": {
                "type": "array",
                "minItems": 1,
                "items": ref("evidence")
            }
        }),
        "q": obj({
            "label": {"enum": VOCABULARY["q"]},
            "evidence_refs": ref("evidence_refs")
        }),
        "e": obj({
            "entity_id": nullable_identifier,
            "evidence_refs": ref("evidence_refs")
        }),
        "rho": obj({
            "relation": {
                "enum": VOCABULARY["rho"]
            },
            "reference_entity_id": nullable_identifier,
            "evidence_refs": ref("evidence_refs")
        }),
        "u": obj({
            "motion": {
                "enum": VOCABULARY["u_motion"]
            },
            "gripper_intention": {
                "enum": VOCABULARY["u_gripper"]
            },
            "evidence_refs": ref("evidence_refs")
        }),
        "g": obj({
            "expected_state": {
                "enum": VOCABULARY["g"]
            },
            "evidence_refs": ref("evidence_refs")
        }),
        "reasoning": obj({
            "q": ref("q"),
            "e": ref("e"),
            "rho": ref("rho"),
            "u": ref("u"),
            "g": ref("g")
        }),
        "provenance": obj({
            "source_kind": {
                "enum": [
                    "synthetic_fixture",
                    "human",
                    "model_assisted",
                    "heuristic"
                ]
            },
            "review_status": {
                "enum": [
                    "draft",
                    "needs_review",
                    "accepted",
                    "rejected"
                ]
            },
            "reviewer_id": nullable_identifier,
            "review_decision": {
                "type": ["string", "null"],
                "enum": [
                    "accepted", "rejected", None
                ]
            },
            "vocabulary_version": {
                "const": "day17_v1"
            },
            "uses_future_information": {
                "const": False
            }
        })
    },
    "allOf": [{
        "if": {
            "properties": {
                "provenance": {
                    "properties": {
                        "source_kind": {
                            "const": "synthetic_fixture"
                        }
                    },
                    "required": ["source_kind"]
                }
            },
            "required": ["provenance"]
        },
        "then": {
            "properties": {
                "context": {
                    "properties": {
                        "dataset_id": {
                            "const": "synthetic_fixture"
                        }
                    }
                },
                "provenance": {
                    "properties": {
                        "review_status": {
                            "const": "draft"
                        },
                        "reviewer_id": {
                            "type": "null"
                        },
                        "review_decision": {
                            "type": "null"
                        }
                    }
                }
            }
        }
    }]
}

# --------------------------------------------------
# 4. Create an explicitly artificial example.
# --------------------------------------------------

fixture = {
    "schema_version": "day17_five_field_v1",
    "record_id": "synthetic_example_001",
    "context": {
        "dataset_id": "synthetic_fixture",
        "episode_id": "artificial_episode_001",
        "time_index": 2,
        "entity_ids": [
            "object_alpha", "object_beta"
        ],
        "evidence": [
            {
                "id": "instruction_t0",
                "kind": "instruction",
                "time_index": 0
            },
            {
                "id": "front_rgb_t2",
                "kind": "rgb_observation",
                "time_index": 2
            },
            {
                "id": "robot_state_t2",
                "kind": "robot_state",
                "time_index": 2
            }
        ]
    },
    "reasoning": {
        "q": {
            "label": "approach",
            "evidence_refs": [
                "instruction_t0", "front_rgb_t2"
            ]
        },
        "e": {
            "entity_id": "object_alpha",
            "evidence_refs": ["front_rgb_t2"]
        },
        "rho": {
            "relation": "left_of",
            "reference_entity_id": "object_beta",
            "evidence_refs": ["front_rgb_t2"]
        },
        "u": {
            "motion": "approach",
            "gripper_intention": "open",
            "evidence_refs": [
                "instruction_t0", "robot_state_t2"
            ]
        },
        "g": {
            "expected_state": "closer_to_target",
            "evidence_refs": [
                "instruction_t0", "front_rgb_t2"
            ]
        }
    },
    "provenance": {
        "source_kind": "synthetic_fixture",
        "review_status": "draft",
        "reviewer_id": None,
        "review_decision": None,
        "vocabulary_version": "day17_v1",
        "uses_future_information": False
    }
}

# Optional standards-level validation.
try:
    import jsonschema
except ImportError:
    print(
        "NOTE: jsonschema unavailable; "
        "standards-level validation deferred"
    )
else:
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(
        schema
    ).validate(fixture)
    print("PASS: optional JSON Schema validation")

# --------------------------------------------------
# 5. Draft annotation guidance.
# --------------------------------------------------

guidelines = """# Day 17 Block 1 — Reasoning Annotation Guidelines

**Scheduled:** October 2, 2026.

**Actual preparation:** October 5, 2026.

**Status:** Proposed research schema, not a verified
annotation dataset or a completed readiness gate.

## 1. Objective

Define a provisional annotation contract for reasoning
associated with robotic manipulation actions.

An annotation describes what can be justified from
the task instruction, visual observation, robot state,
and available history at timestep t.

Do not use future outcomes to label current-step
reasoning as though they were already observed.

## 2. The five-field representation

The existing representation is:

r_t = (q_t, e_t, rho_t, u_t, g_t).

### q — Current subtask

Proposed values include approach, align, grasp,
transport, place, verify, and unknown.

Annotators must justify the selected stage from
available task and observation evidence.

### e — Target entity

Use a scene-local entity identifier with evidence
that it refers to the intended manipulation target.

An entity identifier is not automatically grounded
merely because it appears in an annotation file.

Use null when the target cannot be established.

### rho — Spatial relationship

Record the relation together with its reference
entity when a reference object is required.

Relationships such as left_of and right_of require
a specified coordinate frame and viewpoint policy
before they can be treated as comparable labels.

Use none or unknown when appropriate.

### u — Intended action

Record both motion intention and gripper intention
within this field.

Gripper intention is not a separate sixth field.

The intended gripper state must be distinguished
from a measured, already executed gripper action.

### g — Expected resulting state

Record the intended result of the action using
information available at annotation time.

Do not infer g from the actual future trajectory
during an evaluation intended to test prediction
faithfulness.

## 3. Temporal grounding and provenance

Each record must identify its dataset, episode,
current timestep, scene-local entities, and
available evidence references.

Each evidence reference must be associated with
a source kind and timestep.

Evidence from a later timestep must be rejected
by the forthcoming semantic validator.

Evidence identifiers must be unique within a
record; references must resolve to known evidence.

All annotation fields require evidence references.

These metadata checks cannot by themselves prove
that the underlying images or descriptions support
the assigned label.

## 4. Review and uncertainty

The categories are proposed vocabulary values,
not ground-truth labels.

Unknown or unavailable information should be
recorded explicitly rather than guessed.

Review status and the identities of reviewers must
be recorded. Accepted annotations require genuine,
traceable external review evidence; setting a
status flag does not establish that evidence.

Model-assisted or heuristic labels require
separate validation before supervised training.

The synthetic example bundled with this contract
does not come from LIBERO, and its object labels
are artificial.

## 5. Cross-field consistency requirements

The independent validator must check:

- Exactly five reasoning fields.
- No sixth gripper field.
- Valid vocabulary and field types.
- Existing scene-local target and reference IDs.
- Resolved and nonfuture evidence references.
- Unique evidence and entity identifiers.
- Coherent unknown and missing-reference use.
- Compatible motion/gripper intentions.
- Review status and provenance consistency.
- Explicit rejection of future-information flags.

These structural safeguards do not establish
semantic correctness or inter-annotator agreement.

## 6. Readiness and research limitations

G1 field semantics remains UNVERIFIED.

G2 ground-truth annotations remains UNVERIFIED.

G3 trajectory-safe data splits remains UNVERIFIED.

G4 native training-loss integration remains UNVERIFIED.

G5 parameter isolation remains UNVERIFIED.

G6 controls and metrics remains UNVERIFIED.

G7 compute and safety remains UNVERIFIED.

No actual LIBERO annotations have been accepted.

No pretrained inference, policy training, or
simulator actions are performed in this block.

## 7. Next validation step

Implement an independent Python validator that
enforces referential, temporal, and cross-field
constraints not expressible in the basic schema.

Test deliberately corrupted examples in memory.

Keep annotation schema development distinct from
semantic review of real demonstrations.
"""

emit(SCHEMA_PATH, json_text(schema))
emit(FIXTURE_PATH, json_text(fixture))
emit(GUIDE_PATH, guidelines)

# --------------------------------------------------
# 6. Persist exact provenance.
# --------------------------------------------------

manifest = {
    "schema_version": "day17_block1_contract_manifest_v1",
    "scheduled_research_date": "2026-10-02",
    "actual_preparation_date": "2026-10-05",
    "starting_commit": "8fe37d0",
    "reasoning_fields": FIELDS,
    "gripper_intention_in_u": True,
    "vocabulary_status": "proposed_unreviewed",
    "source_file_sha256": source_hashes,
    "schema_path": str(SCHEMA_PATH),
    "schema_sha256": sha(ROOT / SCHEMA_PATH),
    "fixture_path": str(FIXTURE_PATH),
    "fixture_sha256": sha(ROOT / FIXTURE_PATH),
    "guidelines_path": str(GUIDE_PATH),
    "guidelines_sha256": sha(ROOT / GUIDE_PATH),
    "fixture_is_synthetic": True,
    "real_annotations_reviewed": 0,
    "real_annotations_accepted": 0,
    "training_readiness_gates": (
        closure["training_readiness_gates"]
    ),
    "g1_verified": False,
    "g2_verified": False,
    "additional_model_inferences": 0,
    "additional_adapter_training_steps": 0,
    "additional_simulator_actions": 0,
    "independent_verification_completed": False
}

emit(MANIFEST_PATH, json_text(manifest))

# --------------------------------------------------
# 7. Final integrity check.
# --------------------------------------------------

for relative, fingerprint in source_hashes.items():
    require(
        sha(ROOT / relative) == fingerprint,
        "Existing source changed: " + relative,
    )

require(
    sha(original_form)
    == closure["original_form_sha256"],
    "Original university form changed",
)

require(
    list(fixture["reasoning"]) == FIELDS,
    "Synthetic fixture does not preserve five fields",
)

require(
    len(schema["$defs"]["reasoning"]["properties"])
    == 5,
    "Incorrect reasoning schema",
)

require(
    not manifest["g1_verified"]
    and not manifest["g2_verified"],
    "Annotation readiness asserted prematurely",
)

print()
print("PASS: five-field provisional annotation contract")
print("PASS: synthetic example separated from real data")
print("PASS: six source fingerprints preserved")
print("PASS: all seven readiness gates remain unverified")
print("PASS: original university form unchanged")
print("PASS: zero inference, training or simulation")
print("DAY 17 BLOCK 1 CONTRACT GENERATION: PASS")
