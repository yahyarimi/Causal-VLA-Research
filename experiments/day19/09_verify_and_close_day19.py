from pathlib import Path
import copy
import json
import subprocess

REVIEW = Path(
    "outputs/day19/08_visual_protocol_review_result.json"
)

PROTOCOL = Path(
    "outputs/day19/03_five_field_annotation_protocol.json"
)

PILOT = Path(
    "outputs/day19/06_protocol_validation_pilot_verification.json"
)

DAILY = Path(
    "reports/daily/2026-10-04_catchup.md"
)

LEDGER = Path(
    "notes/paper1/claim_evidence_ledger.md"
)

CLOSURE_NOTE = Path(
    "notes/day19_closure.md"
)

CLOSURE_JSON = Path(
    "outputs/day19/09_day19_closure.json"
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
print("DAY 19 BLOCK 4 — INDEPENDENT G1 / CLOSURE VERIFICATION")
print("=" * 72)

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

r = json.loads(REVIEW.read_text())
p = json.loads(PROTOCOL.read_text())
v = json.loads(PILOT.read_text())

# ---------------------------------------------------------
# Core review verification
# ---------------------------------------------------------

req(r["reasoning_schema"] == FIELDS, "schema changed")

req(
    r["review_summary"]["packets_reviewed"] == 30,
    "review packet count mismatch"
)

req(
    r["review_summary"]["tasks_reviewed"] == 10,
    "review task count mismatch"
)

req(
    r["review_summary"]["semantic_dimensions_passed"] == 8,
    "review dimensions incomplete"
)

req(
    r["review_summary"]["protocol_contradictions_found"] == 0,
    "protocol contradiction exists"
)

req(
    r["review_summary"]["schema_changes_required"] == 0,
    "schema change required"
)

req(
    r["review_summary"]["reasoning_annotations_created"] == 0,
    "reasoning annotation falsely created"
)

req(
    r["review_summary"]["accepted_ground_truth_annotations"] == 0,
    "ground truth falsely accepted"
)

req(
    r["g1_decision"]["status"] == "verified",
    "G1 not verified"
)

req(
    all(
        x == "unverified"
        for x in r["remaining_gate_status"].values()
    ),
    "G2-G7 falsely promoted"
)

req(
    r["training_ready"] is False,
    "training falsely ready"
)

print("PASS: 30/30 protocol-review packets accounted for")
print("PASS: 8/8 semantic review dimensions passed")
print("PASS: zero protocol contradictions")
print("PASS: zero real reasoning annotations created")
print("PASS: G1 field semantics VERIFIED")
print("PASS: G2-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")

# ---------------------------------------------------------
# Integrity verification
# ---------------------------------------------------------

i = r["integrity"]

req(i["gripper_intention_inside_u"] is True, "gripper rule")
req(i["sixth_reasoning_field_allowed"] is False, "sixth field")
req(i["gripper_open_close_sign_verified"] is False, "sign overclaim")
req(
    i["future_observation_allowed_as_policy_input"] is False,
    "future leakage"
)
req(
    i["temporal_fraction_used_as_semantic_stage"] is False,
    "temporal sampling overclaim"
)
req(
    i["task_text_used_as_timestep_reasoning_label"] is False,
    "task-text label shortcut"
)

req(
    v["verification"]["reasoning_fields_assigned"] == 0,
    "pilot labels changed"
)

req(
    p["annotation_counts"]["accepted_real_annotations"] == 0,
    "Block 2 accepted annotations changed"
)

print("PASS: five-field integrity preserved")
print("PASS: future-state leakage prohibited")
print("PASS: gripper sign convention remains unresolved")
print("PASS: temporal sampling remains non-semantic")

# ---------------------------------------------------------
# Negative tests
# ---------------------------------------------------------

tests = []

def reject(name, mutate, predicate):
    x = copy.deepcopy(r)
    mutate(x)
    req(
        not predicate(x),
        "negative test failed: " + name
    )
    tests.append(name)
    print("REJECTED:", name)

reject(
    "promote G2 without accepted labels",
    lambda x:
        x["remaining_gate_status"].update({
            "G2_ground_truth_annotations": "verified"
        }),
    lambda x:
        x["remaining_gate_status"]
        ["G2_ground_truth_annotations"] == "unverified",
)

reject(
    "promote G3 without real safe split",
    lambda x:
        x["remaining_gate_status"].update({
            "G3_leakage_safe_splits": "verified"
        }),
    lambda x:
        x["remaining_gate_status"]
        ["G3_leakage_safe_splits"] == "unverified",
)

reject(
    "add sixth reasoning field",
    lambda x:
        x.update({
            "reasoning_schema":
                ["q","e","rho","u","g","gripper"]
        }),
    lambda x:
        x["reasoning_schema"] == FIELDS,
)

reject(
    "move gripper outside u",
    lambda x:
        x["integrity"].update({
            "gripper_intention_inside_u": False
        }),
    lambda x:
        x["integrity"]["gripper_intention_inside_u"] is True,
)

reject(
    "assign gripper sign",
    lambda x:
        x["integrity"].update({
            "gripper_open_close_sign_verified": True
        }),
    lambda x:
        x["integrity"]["gripper_open_close_sign_verified"] is False,
)

reject(
    "allow future observation as policy input",
    lambda x:
        x["integrity"].update({
            "future_observation_allowed_as_policy_input": True
        }),
    lambda x:
        x["integrity"]
        ["future_observation_allowed_as_policy_input"] is False,
)

reject(
    "turn temporal fraction into semantic stage",
    lambda x:
        x["integrity"].update({
            "temporal_fraction_used_as_semantic_stage": True
        }),
    lambda x:
        x["integrity"]
        ["temporal_fraction_used_as_semantic_stage"] is False,
)

reject(
    "claim accepted real annotation",
    lambda x:
        x["review_summary"].update({
            "accepted_ground_truth_annotations": 1
        }),
    lambda x:
        x["review_summary"]["accepted_ground_truth_annotations"] == 0,
)

reject(
    "declare training ready",
    lambda x:
        x.update({"training_ready": True}),
    lambda x:
        x["training_ready"] is False,
)

req(len(tests) == 9, "negative-test count mismatch")

print()
print("PASS: 9/9 Day 19 closure integrity violations rejected")

# ---------------------------------------------------------
# Day 19 closure artifact
# ---------------------------------------------------------

closure = {
    "schema_version":
        "day19_closure_v1",

    "scheduled_research_date":
        "2026-10-04",

    "actual_final_closure_date":
        "2026-10-10",

    "starting_commit":
        "6e967bd",

    "block1_commit":
        "152ef9c",

    "block2_commit":
        "ec0ce25",

    "block3_commit":
        "20a0df3",

    "verified_real_data_basis": {
        "task_files":
            10,
        "demonstration_episodes":
            500,
        "timesteps":
            62250,
        "within_episode_transitions":
            61750,
    },

    "day19_pilot": {
        "real_transition_packets":
            30,
        "verified_rgb_images":
            120,
        "visual_review_packets":
            30,
        "semantic_dimensions_passed":
            8,
        "accepted_real_reasoning_annotations":
            0,
    },

    "reasoning_schema":
        FIELDS,

    "gate_status": {
        "G1_field_semantics":
            "verified",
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

    "unresolved_items": [
        "real reviewed ground-truth five-field annotations",
        "real leakage-safe train/validation/test splits",
        "native learned adapter training loss",
        "parameter-isolation verification",
        "experimental controls and evaluation metrics",
        "compute/safety readiness",
        "gripper -1/+1 open-close sign convention",
    ],

    "activity": {
        "model_inferences":
            0,
        "training_steps":
            0,
        "simulator_actions":
            0,
    },

    "day19_status":
        "closed",
}

CLOSURE_JSON.write_text(
    json.dumps(
        closure,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# Daily report
# ---------------------------------------------------------

daily = """# Daily Research Report - October 4, 2026

**Scheduled research date:** October 4, 2026.

**Actual catch-up execution and closure:** October 10, 2026.

## Day 19 Objective

Define and validate an evidence-grounded semantic annotation protocol
for the real five-field reasoning representation `(q,e,rho,u,g)`.

## Block 1 - Real Annotation Evidence Audit

Verified the real evidence available from task context, current
observation, recorded expert action, future observation for offline
review, and reward/done outcome evidence.

The task instruction remains task-level context and is not itself
a timestep-level reasoning label.

No real reasoning annotation was created.

Checkpoint: `152ef9c`.

## Block 2 - Formal Five-Field Semantic Protocol

Defined operational semantics, allowed and prohibited evidence,
canonical vocabularies, ambiguity handling, cross-field consistency
rules, and candidate-versus-ground-truth boundaries for:

- q: current subtask/stage;
- e: relevant entity;
- rho: task-relevant spatial/interaction relation;
- u: immediate action intention including gripper intention;
- g: expected near-term resulting state.

No sixth gripper field is allowed.

Checkpoint: `ec0ce25`.

## Block 3 - Real-Transition Protocol Pilot

Constructed 30 verified real transition evidence packets across all
10 LIBERO-Spatial tasks.

Verified 120 exported RGB images against their HDF5 source arrays.

No q,e,rho,u,g value was assigned.

Temporal coverage positions were not treated as semantic stage labels.

Checkpoint: `20a0df3`.

## Block 4 - Visual Semantic Protocol Review

Reviewed all 30 pilot packets across eight semantic/integrity
dimensions.

All eight dimensions passed.

No schema contradiction or required schema modification was found.

Several one-step transitions are visually subtle; this validates
the need for explicit uncertainty and bounded same-episode temporal
context rather than forced labels.

## G1 Decision

**G1 - Field Semantics: VERIFIED.**

This verifies semantic definitions only.

It does not verify ground-truth reasoning annotations.

## End-of-Day Gate Status

- G1 Field Semantics: VERIFIED
- G2 Ground-Truth Annotations: UNVERIFIED
- G3 Leakage-Safe Splits: UNVERIFIED
- G4 Native Training Loss: UNVERIFIED
- G5 Parameter Isolation: UNVERIFIED
- G6 Controls and Metrics: UNVERIFIED
- G7 Compute and Safety: UNVERIFIED

Accepted real reasoning annotations: **0**.

Training readiness: **FALSE**.

The `-1/+1` gripper open/close sign convention remains unresolved.

No model inference, adapter training, or simulator rollout occurred.

**Day 19 status: CLOSED.**
"""

DAILY.parent.mkdir(parents=True, exist_ok=True)
DAILY.write_text(daily)

# ---------------------------------------------------------
# Closure note
# ---------------------------------------------------------

CLOSURE_NOTE.write_text(
"""# Day 19 Closure

**Scheduled research date:** October 4, 2026.

**Actual closure date:** October 10, 2026.

Day 19 established and validated the real-data semantic annotation
protocol for the five-field representation:

`(q, e, rho, u, g)`

The protocol was tested against 30 verified real LIBERO-Spatial
transition packets spanning all 10 spatial tasks and 120 verified
RGB observations.

The visual semantic review found no contradiction requiring a
schema change.

G1 - Field Semantics is therefore **VERIFIED**.

This promotion is deliberately limited to field semantics.

G2-G7 remain **UNVERIFIED**.

No real five-field annotation has yet been accepted as ground truth.

Training readiness remains **FALSE**.

Gripper intention remains inside `u`.

No sixth field is permitted.

The raw `-1/+1` gripper open/close sign convention remains unresolved.

Future observations remain offline supervision/review evidence only
and cannot be exposed as current-time policy input.

No model inference, learned-adapter training, or simulator rollout
occurred during Day 19.
"""
)

# ---------------------------------------------------------
# Claim-evidence ledger
# ---------------------------------------------------------

ledger = LEDGER.read_text()

heading = "## Day 19 - Five-Field Semantic Protocol and G1 Verification"

req(heading not in ledger, "Day 19 ledger entry already exists")

entry = """## Day 19 - Five-Field Semantic Protocol and G1 Verification

**Scheduled research date:** October 4, 2026.

**Actual catch-up closure:** October 10, 2026.

**Evidence basis:** real LIBERO-Spatial trajectory contract from Day 18,
30 verified real transition evidence packets across all 10 spatial tasks,
120 source-matched RGB images, and visual protocol review across eight
semantic/integrity dimensions.

**Reasoning schema:** exactly `(q,e,rho,u,g)`.

`u` includes gripper intention. No sixth reasoning field is allowed.

**G1 decision:** VERIFIED.

The verified scope is field semantics only: q, e, rho, u, and g have
distinct, operational, evidence-grounded definitions usable for real
annotation work.

**Ground truth:** 0 accepted real five-field reasoning annotations.

**G2-G7:** UNVERIFIED.

**Training readiness:** FALSE.

**Outstanding action-semantic limitation:** action[6] is consistent with
the gripper-control channel, but its `-1/+1` open/close sign convention
remains unresolved.

**Future-state safeguard:** observation_(t+1) may be used for offline
review of g but must not be exposed as current-time policy input.

**Experimental activity:** zero model inference, adapter training, and
simulator rollout.
"""

LEDGER.write_text(
    ledger.rstrip()
    + "\n\n"
    + entry.strip()
    + "\n"
)

print()
print("PASS: Day 19 closure JSON created")
print("PASS: Day 19 daily report created")
print("PASS: Day 19 closure note created")
print("PASS: claim-evidence ledger updated")
print("PASS: G1 VERIFIED")
print("PASS: G2-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("DAY 19 BLOCK 4 INDEPENDENT VERIFICATION: PASS")
print("DAY 19: CLOSED")
