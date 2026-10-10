from pathlib import Path
import json
import subprocess

MANIFEST = Path(
    "outputs/day19/05_protocol_validation_pilot_manifest.json"
)

VERIFY = Path(
    "outputs/day19/06_protocol_validation_pilot_verification.json"
)

PROTOCOL = Path(
    "outputs/day19/03_five_field_annotation_protocol.json"
)

OUT_JSON = Path(
    "outputs/day19/07_visual_protocol_review_checklist.json"
)

OUT_NOTE = Path(
    "notes/day19_block4_visual_protocol_review.md"
)

EXPECTED_HEAD = "20a0df3"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 19 BLOCK 4 — VISUAL PROTOCOL REVIEW PREPARATION")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository gate
# ---------------------------------------------------------

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

status = set(filter(
    None,
    git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all"
    ).splitlines()
))

allowed = {
    "?? experiments/day19/07_build_visual_protocol_review.py",
    "?? outputs/day19/07_visual_protocol_review_checklist.json",
    "?? outputs/day19/07_visual_protocol_review.txt",
    "?? notes/day19_block4_visual_protocol_review.md",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

# ---------------------------------------------------------
# 2. Load verified evidence
# ---------------------------------------------------------

manifest = json.loads(MANIFEST.read_text())
verify = json.loads(VERIFY.read_text())
protocol = json.loads(PROTOCOL.read_text())

req(
    manifest["reasoning_schema"] == FIELDS,
    "manifest schema changed"
)

req(
    protocol["global_rules"]["reasoning_fields"] == FIELDS,
    "protocol schema changed"
)

req(
    verify["verification"]["packet_count"] == 30,
    "expected 30 verified packets"
)

req(
    verify["verification"]["images_verified"] == 120,
    "expected 120 verified images"
)

req(
    verify["verification"]["reasoning_fields_assigned"] == 0,
    "reasoning fields already assigned"
)

req(
    verify["verification"]["candidate_annotations"] == 0,
    "candidate annotations already exist"
)

req(
    verify["verification"]["accepted_annotations"] == 0,
    "accepted annotations already exist"
)

# ---------------------------------------------------------
# 3. Review dimensions
# ---------------------------------------------------------

review_dimensions = {
    "q_stage_semantics": {
        "question":
            "Can the broader manipulation stage be determined or "
            "legitimately marked uncertain without copying task text?",
        "pass_condition":
            "The protocol offers a usable stage vocabulary and an "
            "uncertain option without relying on filename/task-goal shortcuts.",
    },

    "e_entity_semantics": {
        "question":
            "Can the currently relevant entity be grounded from task "
            "context plus current visual evidence?",
        "pass_condition":
            "The protocol allows the direct semantic target/reference "
            "to be selected or marked uncertain without assuming the "
            "same entity at every timestep.",
    },

    "rho_relation_semantics": {
        "question":
            "Can a task-relevant relation be expressed without relying "
            "on unverified coordinate-axis assumptions?",
        "pass_condition":
            "The protocol supports relational grounding or uncertain "
            "while preserving the coordinate-frame safeguard.",
    },

    "u_action_intention_semantics": {
        "question":
            "Can immediate action intention be separated from broader q "
            "while keeping gripper intention inside u?",
        "pass_condition":
            "The protocol supports arm intention plus gripper intention "
            "without introducing a sixth field or inferring raw sign semantics.",
    },

    "g_expected_state_semantics": {
        "question":
            "Can an expected near-term state be formulated from timestep t "
            "and then reviewed using t+1 without leaking future input?",
        "pass_condition":
            "The protocol separates expectation from future-state review.",
    },

    "cross_field_consistency": {
        "question":
            "Can q,e,rho,u,g be interpreted together without collapsing "
            "multiple fields into the same concept?",
        "pass_condition":
            "q remains stage, e entity, rho relation, u immediate intention, "
            "and g expected consequence.",
    },

    "uncertainty_handling": {
        "question":
            "Can ambiguous evidence be represented without fabricating precision?",
        "pass_condition":
            "Each uncertain semantic situation can be deferred or marked uncertain.",
    },

    "temporal_integrity": {
        "question":
            "Does review use only same-episode temporal context and preserve "
            "the t versus t+1 boundary?",
        "pass_condition":
            "No cross-episode context and no future observation used as "
            "current policy input.",
    },
}

# ---------------------------------------------------------
# 4. Build 30-packet review checklist
# ---------------------------------------------------------

packet_reviews = []

for packet in manifest["packets"]:
    packet_reviews.append({
        "packet_id":
            packet["packet_id"],

        "task_file":
            packet["task_file"],

        "instruction":
            packet["instruction"],

        "episode_id":
            packet["episode_id"],

        "t":
            packet["t"],

        "t_plus_1":
            packet["t_plus_1"],

        "temporal_fraction":
            packet["temporal_fraction"],

        "review_items": {
            key: {
                "status":
                    "pending_human_visual_review",
                "notes":
                    None,
            }
            for key in review_dimensions
        },

        "reasoning_annotation_created":
            False,

        "candidate_ground_truth_created":
            False,
    })

req(len(packet_reviews) == 30, "expected 30 review entries")

# ---------------------------------------------------------
# 5. Global G1 decision rule
# ---------------------------------------------------------

g1_rule = {
    "gate":
        "G1_field_semantics",

    "current_status":
        "unverified",

    "promotion_requirement":
        "G1 may be promoted only after real visual review establishes "
        "that q,e,rho,u,g have distinct, usable, evidence-grounded "
        "operational meanings across the pilot without prohibited shortcuts.",

    "minimum_required_review": {
        "packets_reviewed":
            30,
        "tasks_represented":
            10,
        "review_dimensions_per_packet":
            len(review_dimensions),
        "unresolved_protocol_contradictions":
            0,
    },

    "does_not_require": [
        "accepted ground-truth reasoning annotations",
        "training split creation",
        "model training",
        "model inference",
        "simulator rollout",
    ],

    "does_not_promote": [
        "G2_ground_truth_annotations",
        "G3_leakage_safe_splits",
        "G4_native_training_loss",
        "G5_parameter_isolation",
        "G6_controls_and_metrics",
        "G7_compute_and_safety",
    ],
}

# ---------------------------------------------------------
# 6. Integrity constraints
# ---------------------------------------------------------

integrity_constraints = [
    "The visual review evaluates protocol usability, not model performance.",
    "No q,e,rho,u,g values are created merely to pass G1.",
    "Task filenames are not timestep-level reasoning labels.",
    "Task instructions are context, not direct timestep labels.",
    "Temporal sampling fractions are not semantic stages.",
    "Gripper intention remains inside u.",
    "No sixth reasoning field is allowed.",
    "The -1/+1 action[6] open-close sign convention remains unresolved.",
    "Observation_(t+1) is offline review evidence only.",
    "Ambiguous cases must remain uncertain rather than fabricated.",
    "G2-G7 cannot be promoted by this review.",
]

# ---------------------------------------------------------
# 7. Output object
# ---------------------------------------------------------

result = {
    "schema_version":
        "day19_block4_visual_protocol_review_v1",

    "scheduled_research_date":
        "2026-10-04",

    "actual_catchup_execution_date":
        "2026-10-10",

    "starting_commit":
        EXPECTED_HEAD,

    "review_pdf":
        verify["review_pack"]["pdf_path"],

    "review_pdf_sha256":
        verify["review_pack"]["pdf_sha256"],

    "review_scope": {
        "task_count":
            10,
        "packet_count":
            30,
        "verified_rgb_images":
            120,
        "reasoning_labels_before_review":
            0,
    },

    "review_dimensions":
        review_dimensions,

    "packet_reviews":
        packet_reviews,

    "g1_decision_rule":
        g1_rule,

    "integrity_constraints":
        integrity_constraints,

    "review_status": {
        "packets_reviewed":
            0,
        "packets_pending":
            30,
        "protocol_contradictions_found":
            0,
        "G1_field_semantics":
            "unverified_pending_human_visual_review",
    },

    "other_gate_status": {
        "G2_ground_truth_annotations":
            "unverified",
        "G3_leakage_safe_splits":
            "unverified",
        "G4_native_training_loss":
            "unverified",
        "G5_parameter_isolation":
            "unverified",
        "G6_controls_and_metrics":
            "unverified",
        "G7_compute_and_safety":
            "unverified",
    },

    "training_ready":
        False,

    "activity": {
        "model_inferences":
            0,
        "training_steps":
            0,
        "simulator_actions":
            0,
    },
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 8. Human review note
# ---------------------------------------------------------

note = """# Day 19 Block 4 — Real Visual Protocol Review

**Scheduled research date:** October 4, 2026.

**Actual catch-up execution:** October 10, 2026.

**Starting checkpoint:** `20a0df3`.

## Purpose

The final Day 19 block evaluates whether the five-field protocol is
actually usable on verified real LIBERO transitions.

This is a semantic-protocol review, not a ground-truth annotation
exercise and not a model experiment.

## Evidence

The review uses:

- 10 LIBERO-Spatial tasks;
- 30 verified real transition packets;
- 120 source-matched RGB images;
- current numeric robot state;
- expert action;
- next observation for offline review only;
- the 10-page visual review PDF produced in Block 3.

## Review Dimensions

Every packet is reviewed for:

1. q stage semantics;
2. e entity semantics;
3. rho relation semantics;
4. u immediate intention semantics;
5. g expected-state semantics;
6. cross-field consistency;
7. uncertainty handling;
8. temporal integrity.

## G1 Promotion Rule

G1 may be promoted only if review confirms that all five fields have
distinct, operational, evidence-grounded meanings that can be used
on real transitions without relying on prohibited shortcuts.

G1 verification does not require accepting real ground-truth labels.

Therefore G1 and G2 are deliberately separate.

## Integrity Constraints

No reasoning labels are created merely to verify field semantics.

Task text is not treated as timestep reasoning.

Temporal sampling position is not a semantic stage.

Gripper intention remains inside u.

No sixth reasoning field is permitted.

The -1/+1 gripper sign convention remains unresolved.

Future observation remains offline review evidence only.

Ambiguous cases must remain uncertain.

G2-G7 cannot be promoted by this review.

## Current Status

Packets reviewed: **0/30**.

G1: **UNVERIFIED pending human visual review**.

G2-G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No inference, training, or simulator rollout occurred.
"""

OUT_NOTE.write_text(note)

print("PASS: 30 verified pilot packets loaded")
print("PASS: 120 verified RGB images referenced")
print("PASS: 8 semantic/integrity review dimensions defined")
print("PASS: packet-level human review checklist created")
print("PASS: G1 promotion criteria explicitly defined")
print("PASS: G1 remains unverified before human review")
print("PASS: G2-G7 remain unverified")
print("PASS: zero reasoning annotations created")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print("DAY 19 BLOCK 4 VISUAL REVIEW PREPARATION: PASS")

print()
print("REVIEW PDF:")
print(verify["review_pack"]["pdf_path"])
