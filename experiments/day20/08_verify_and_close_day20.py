from pathlib import Path
import copy
import json
import subprocess

ACCEPTED = Path(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)

CANDIDATES = Path(
    "outputs/day20/03_real_candidate_annotations.json"
)

REVIEW = Path(
    "outputs/day20/06_independent_annotation_review.json"
)

LEDGER = Path(
    "notes/paper1/claim_evidence_ledger.md"
)

DAILY = Path(
    "reports/daily/2026-10-05_catchup.md"
)

CLOSURE_NOTE = Path(
    "notes/day20_closure.md"
)

CLOSURE_JSON = Path(
    "outputs/day20/08_day20_closure.json"
)

EXPECTED_HEAD = "b2fec1f"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 20 BLOCK 4 — INDEPENDENT G2 / CLOSURE VERIFICATION")
print("=" * 72)

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

a = json.loads(ACCEPTED.read_text())
c = json.loads(CANDIDATES.read_text())
r = json.loads(REVIEW.read_text())

accepted = a["accepted_annotations"]

# ---------------------------------------------------------
# 1. Independent acceptance checks
# ---------------------------------------------------------

req(len(accepted) == 10, "expected 10 accepted annotations")

req(
    a["acceptance_basis"]["candidate_annotations"] == 10,
    "candidate count mismatch"
)

req(
    a["acceptance_basis"]["independently_reviewed"] == 10,
    "review count mismatch"
)

req(
    a["acceptance_basis"]["review_passed"] == 10,
    "review-pass count mismatch"
)

req(
    a["acceptance_basis"]["researcher_approved"] == 10,
    "researcher approval count mismatch"
)

req(
    a["acceptance_basis"]["accepted_project_ground_truth"] == 10,
    "accepted count mismatch"
)

req(
    a["researcher_approval"]["approval_confirmed"] is True,
    "researcher approval missing"
)

req(
    a["researcher_approval"]["approval_statement"]
    == "Approve all 10 candidate annotations",
    "researcher approval statement changed"
)

req(
    c["accepted_ground_truth_annotation_count"] == 0,
    "candidate provenance artifact was altered"
)

req(
    r["review_counts"]["accepted_ground_truth"] == 0,
    "Block 3 review provenance artifact was altered"
)

req(
    r["review_counts"]["review_passed"] == 10,
    "Block 3 review-pass count changed"
)

print("PASS: 10 candidate provenance records preserved")
print("PASS: 10/10 independent reviews preserved")
print("PASS: explicit researcher approval verified")
print("PASS: 10/10 accepted-reference annotations present")

# ---------------------------------------------------------
# 2. Reasoning-integrity checks
# ---------------------------------------------------------

req(
    a["reasoning_schema"] == FIELDS,
    "global reasoning schema changed"
)

for x in accepted:
    rr = x["reasoning"]

    req(
        set(rr.keys()) == set(FIELDS),
        f"{x['packet_id']}: reasoning schema changed"
    )

    req(
        set(rr["u"].keys())
        == {"arm_intention", "gripper_intention"},
        f"{x['packet_id']}: u structure changed"
    )

    req(
        rr["u"]["gripper_intention"] == "uncertain",
        f"{x['packet_id']}: gripper semantics overclaimed"
    )

    req(
        x["accepted_ground_truth"] is True,
        f"{x['packet_id']}: acceptance missing"
    )

req(
    len({
        x["task_file"]
        for x in accepted
    }) == 10,
    "accepted annotations do not span 10 tasks"
)

task04 = next(
    x for x in accepted
    if x["packet_id"]
    == "task04_demo_0_slot2_t0056"
)

req(task04["reasoning"]["q"] == "uncertain", "task04 q")
req(task04["reasoning"]["e"] == "uncertain", "task04 e")
req(
    task04["reasoning"]["u"]["arm_intention"]
    == "uncertain",
    "task04 u"
)
req(task04["reasoning"]["g"] == "uncertain", "task04 g")

req(
    a["causal_integrity"]
    ["future_observation_used_as_policy_input"] is False,
    "future-state leakage"
)

req(
    a["uncertainty_integrity"]
    ["raw_gripper_open_close_sign_verified"] is False,
    "gripper sign overclaim"
)

print("PASS: exact five-field schema preserved")
print("PASS: gripper intention remains inside u")
print("PASS: all gripper intentions remain uncertain")
print("PASS: task04 uncertainty preserved")
print("PASS: future-state leakage prohibited")
print("PASS: gripper sign convention remains unresolved")

# ---------------------------------------------------------
# 3. Gate checks
# ---------------------------------------------------------

gates = a["gate_status_after_researcher_acceptance"]

req(
    gates["G1_field_semantics"] == "verified",
    "G1 not verified"
)

req(
    gates["G2_ground_truth_annotations"] == "verified",
    "G2 not verified"
)

for gate in [
    "G3_leakage_safe_splits",
    "G4_native_training_loss",
    "G5_parameter_isolation",
    "G6_controls_and_metrics",
    "G7_compute_and_safety",
]:
    req(
        gates[gate] == "unverified",
        f"{gate} falsely promoted"
    )

req(
    a["training_ready"] is False,
    "training falsely ready"
)

print("PASS: G1 VERIFIED")
print("PASS: G2 VERIFIED")
print("PASS: G3-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")

# ---------------------------------------------------------
# 4. Negative integrity tests
# ---------------------------------------------------------

tests = []

def reject(name, mutate, predicate):
    x = copy.deepcopy(a)
    mutate(x)

    req(
        not predicate(x),
        "negative test failed: " + name
    )

    tests.append(name)
    print("REJECTED:", name)

reject(
    "remove researcher approval",
    lambda x:
        x["researcher_approval"].update({
            "approval_confirmed": False
        }),
    lambda x:
        x["researcher_approval"]["approval_confirmed"] is True,
)

reject(
    "reduce accepted count to nine",
    lambda x:
        x["acceptance_basis"].update({
            "accepted_project_ground_truth": 9
        }),
    lambda x:
        x["acceptance_basis"]["accepted_project_ground_truth"] == 10,
)

reject(
    "demote G2 after acceptance",
    lambda x:
        x["gate_status_after_researcher_acceptance"].update({
            "G2_ground_truth_annotations": "unverified"
        }),
    lambda x:
        x["gate_status_after_researcher_acceptance"]
        ["G2_ground_truth_annotations"] == "verified",
)

reject(
    "prematurely promote G3",
    lambda x:
        x["gate_status_after_researcher_acceptance"].update({
            "G3_leakage_safe_splits": "verified"
        }),
    lambda x:
        x["gate_status_after_researcher_acceptance"]
        ["G3_leakage_safe_splits"] == "unverified",
)

reject(
    "add sixth reasoning field",
    lambda x:
        x.update({
            "reasoning_schema":
                ["q", "e", "rho", "u", "g", "gripper"]
        }),
    lambda x:
        x["reasoning_schema"] == FIELDS,
)

reject(
    "assign gripper sign semantics",
    lambda x:
        x["uncertainty_integrity"].update({
            "raw_gripper_open_close_sign_verified": True
        }),
    lambda x:
        x["uncertainty_integrity"]
        ["raw_gripper_open_close_sign_verified"] is False,
)

reject(
    "allow future observation as policy input",
    lambda x:
        x["causal_integrity"].update({
            "future_observation_used_as_policy_input": True
        }),
    lambda x:
        x["causal_integrity"]
        ["future_observation_used_as_policy_input"] is False,
)

def alter_task04(x):
    item = next(
        y for y in x["accepted_annotations"]
        if y["packet_id"]
        == "task04_demo_0_slot2_t0056"
    )
    item["reasoning"]["q"] = "align_for_grasp"

reject(
    "replace task04 uncertainty",
    alter_task04,
    lambda x:
        next(
            y for y in x["accepted_annotations"]
            if y["packet_id"]
            == "task04_demo_0_slot2_t0056"
        )["reasoning"]["q"] == "uncertain",
)

reject(
    "declare training ready",
    lambda x:
        x.update({"training_ready": True}),
    lambda x:
        x["training_ready"] is False,
)

reject(
    "claim dataset-wide annotation",
    lambda x:
        x.update({
            "ground_truth_scope":
                "all 61750 transitions annotated"
        }),
    lambda x:
        "does not claim annotation of all 61,750 transitions"
        in x["ground_truth_scope"],
)

req(len(tests) == 10, "negative-test count mismatch")

print()
print("PASS: 10/10 Day 20 closure integrity violations rejected")

# ---------------------------------------------------------
# 5. Closure artifact
# ---------------------------------------------------------

closure = {
    "schema_version":
        "day20_closure_v1",

    "scheduled_research_date":
        "2026-10-05",

    "actual_final_closure_date":
        "2026-10-13",

    "day20_starting_commit":
        "56d04d3",

    "block1_commit":
        "f74cd70",

    "block2_commit":
        "2dc79d6",

    "block3_commit":
        "b2fec1f",

    "reasoning_schema":
        FIELDS,

    "annotation_pipeline": {
        "selected_real_transitions":
            10,
        "candidate_annotations_created":
            10,
        "independently_reviewed":
            10,
        "review_passed":
            10,
        "researcher_approved":
            10,
        "accepted_project_ground_truth":
            10,
    },

    "annotation_scope":
        "10 selected real LIBERO-Spatial transitions spanning "
        "10 tasks; not dataset-wide annotation coverage",

    "uncertainty": {
        "task04_deliberate_uncertainty_retained":
            True,
        "all_gripper_intentions_uncertain":
            True,
        "gripper_sign_convention_resolved":
            False,
    },

    "gate_status": {
        "G1_field_semantics":
            "verified",
        "G2_ground_truth_annotations":
            "verified",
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

    "day20_status":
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
# 6. Daily report
# ---------------------------------------------------------

daily = """# Daily Research Report - October 5, 2026

**Scheduled research date:** October 5, 2026.

**Actual catch-up execution and closure:** October 13, 2026.

## Day 20 Objective

Move from verified field semantics to the first reviewed and
researcher-approved real five-field annotations.

## Block 1 — Real Annotation Set Selection

Selected 10 real LIBERO-Spatial transitions from the verified Day 19
pilot pool.

The set spans all 10 spatial tasks and uses balanced temporal coverage:
3 early, 4 middle, and 3 late sampling positions.

Sampling fraction was not used as a semantic stage label.

Checkpoint: `f74cd70`.

## Block 2 — Candidate Annotation Creation

Created 10 protocol-compliant candidate annotations using exactly:

`(q,e,rho,u,g)`

No candidate was accepted as ground truth during creation.

All gripper intentions remained `uncertain`.

One genuinely ambiguous transition retained uncertainty in multiple
fields instead of forcing a precise interpretation.

Checkpoint: `2dc79d6`.

## Block 3 — Independent Annotation Review

Reviewed all 10 candidates against bounded same-episode context,
current observations, expert action, and t+1 for offline consistency
checking only.

Results:

- review completed: 10/10;
- review passed: 10/10;
- revisions required: 0;
- rejected: 0.

No candidate was promoted automatically.

Checkpoint: `b2fec1f`.

## Block 4 — Researcher Approval and G2 Decision

The researcher explicitly approved all 10 reviewed candidates.

The accepted-reference artifact therefore contains 10 real,
reviewed, researcher-approved five-field annotations spanning all
10 LIBERO-Spatial tasks.

The accepted scope is limited to these selected transitions and
does not imply dataset-wide annotation coverage.

## End-of-Day Gate Status

- G1 Field Semantics: VERIFIED
- G2 Ground-Truth Annotations: VERIFIED
- G3 Leakage-Safe Splits: UNVERIFIED
- G4 Native Training Loss: UNVERIFIED
- G5 Parameter Isolation: UNVERIFIED
- G6 Controls and Metrics: UNVERIFIED
- G7 Compute and Safety: UNVERIFIED

Accepted real annotations: **10**.

Training readiness: **FALSE**.

Gripper intention remains inside `u`.

The action[6] -1/+1 open/close sign convention remains unresolved.

No model inference, adapter training, or simulator rollout occurred.

**Day 20 status: CLOSED.**
"""

DAILY.parent.mkdir(
    parents=True,
    exist_ok=True
)

DAILY.write_text(
    daily.rstrip() + "\n"
)

# ---------------------------------------------------------
# 7. Closure note
# ---------------------------------------------------------

CLOSURE_NOTE.write_text(
"""# Day 20 Closure

**Scheduled research date:** October 5, 2026.

**Actual closure date:** October 13, 2026.

Day 20 established the first accepted real five-field annotation set.

Pipeline:

- 10 real transitions selected;
- 10 candidate `(q,e,rho,u,g)` annotations created;
- 10/10 independently reviewed;
- 10/10 passed review;
- explicit researcher approval received;
- 10 accepted project reference / ground-truth annotations produced.

The accepted set spans all 10 LIBERO-Spatial tasks represented in the
pilot.

The claim is intentionally limited to these 10 transitions.

It does not imply that the full real dataset has been annotated.

G1 — Field Semantics: **VERIFIED**.

G2 — Ground-Truth Annotations: **VERIFIED**.

G3-G7 remain **UNVERIFIED**.

Training readiness remains **FALSE**.

Gripper intention remains inside `u`.

All accepted gripper-intention values remain `uncertain` because the
raw action[6] -1/+1 open/close sign convention remains unresolved.

The deliberately ambiguous task04 annotation retains uncertainty
rather than fabricated precision.

Future observation was used only for offline review and cannot become
current-time policy input.

No model inference, learned-adapter training, or simulator rollout
occurred during Day 20.
""".rstrip() + "\n"
)

# ---------------------------------------------------------
# 8. Claim-evidence ledger
# ---------------------------------------------------------

ledger = LEDGER.read_text()

heading = (
    "## Day 20 - First Accepted Real Five-Field Annotations "
    "and G2 Verification"
)

req(
    heading not in ledger,
    "Day 20 ledger entry already exists"
)

entry = """## Day 20 - First Accepted Real Five-Field Annotations and G2 Verification

**Scheduled research date:** October 5, 2026.

**Actual catch-up closure:** October 13, 2026.

**Evidence basis:** 10 selected real LIBERO-Spatial transitions spanning
10 tasks, protocol-compliant five-field candidate annotations, bounded
same-episode evidence review, 10/10 review passes, and explicit researcher
approval of all 10 annotations.

**Reasoning schema:** exactly `(q,e,rho,u,g)`.

**Accepted real annotations:** 10.

The accepted scope is limited to the selected Day 20 pilot transitions;
no dataset-wide annotation claim is made.

**G1 Field Semantics:** VERIFIED.

**G2 Ground-Truth Annotations:** VERIFIED.

**G3-G7:** UNVERIFIED.

**Training readiness:** FALSE.

**Uncertainty integrity:** the ambiguous task04 record retains uncertainty,
and all gripper intentions remain uncertain because the action[6] -1/+1
open/close sign convention remains unresolved.

**Future-state safeguard:** observation_(t+1) was used only for offline
consistency review and must not be exposed as current-time policy input.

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
print("PASS: Day 20 closure JSON created")
print("PASS: Day 20 daily report created")
print("PASS: Day 20 closure note created")
print("PASS: claim-evidence ledger updated")
print("PASS: accepted real annotation count = 10")
print("PASS: G1 VERIFIED")
print("PASS: G2 VERIFIED")
print("PASS: G3-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("DAY 20 BLOCK 4 INDEPENDENT VERIFICATION: PASS")
print("DAY 20: CLOSED")
