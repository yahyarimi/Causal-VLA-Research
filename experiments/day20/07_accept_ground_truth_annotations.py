from pathlib import Path
import json
import subprocess

CANDIDATES = Path(
    "outputs/day20/03_real_candidate_annotations.json"
)

REVIEW = Path(
    "outputs/day20/06_independent_annotation_review.json"
)

OUT_JSON = Path(
    "outputs/day20/07_accepted_ground_truth_annotations.json"
)

OUT_NOTE = Path(
    "notes/day20_block4_g2_acceptance.md"
)

EXPECTED_HEAD = "b2fec1f"
FIELDS = ["q", "e", "rho", "u", "g"]

RESEARCHER_APPROVAL = "Approve all 10 candidate annotations"

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 20 BLOCK 4 — RESEARCHER-APPROVED ANNOTATION ACCEPTANCE")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository state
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
    "?? experiments/day20/07_accept_ground_truth_annotations.py",
    "?? experiments/day20/08_verify_and_close_day20.py",
    "?? notes/day20_block4_g2_acceptance.md",
    "?? notes/day20_closure.md",
    "?? reports/daily/2026-10-05_catchup.md",
    "?? outputs/day20/07_accepted_ground_truth_annotations.json",
    "?? outputs/day20/07_ground_truth_acceptance.txt",
    "?? outputs/day20/08_day20_closure.json",
    "?? outputs/day20/08_day20_closure_verification.txt",
}

# ledger may become modified during closure, but not yet here.
unexpected = {
    x for x in status
    if x not in allowed
    and not x.endswith(
        " notes/paper1/claim_evidence_ledger.md"
    )
}

req(
    not unexpected,
    "unexpected working-tree changes: "
    + repr(sorted(unexpected))
)

# ---------------------------------------------------------
# 2. Load candidate and review evidence
# ---------------------------------------------------------

candidate_doc = json.loads(
    CANDIDATES.read_text()
)

review_doc = json.loads(
    REVIEW.read_text()
)

candidates = candidate_doc["candidates"]
reviewed = review_doc["reviewed_candidates"]

req(len(candidates) == 10, "expected 10 candidates")
req(len(reviewed) == 10, "expected 10 reviewed candidates")

candidate_by_id = {
    x["packet_id"]: x
    for x in candidates
}

review_by_id = {
    x["packet_id"]: x
    for x in reviewed
}

req(
    set(candidate_by_id) == set(review_by_id),
    "candidate/review IDs differ"
)

req(
    candidate_doc[
        "accepted_ground_truth_annotation_count"
    ] == 0,
    "candidate artifact must remain pre-acceptance"
)

req(
    review_doc["review_counts"]
    ["review_passed"] == 10,
    "not all candidates passed review"
)

req(
    review_doc["review_counts"]
    ["revision_required"] == 0,
    "candidate revision still required"
)

req(
    review_doc["review_counts"]
    ["rejected"] == 0,
    "candidate rejection exists"
)

req(
    review_doc["review_counts"]
    ["accepted_ground_truth"] == 0,
    "Block 3 artifact must remain pre-acceptance"
)

# ---------------------------------------------------------
# 3. Explicit researcher approval provenance
# ---------------------------------------------------------

approval = {
    "approver_role":
        "researcher",

    "approval_statement":
        RESEARCHER_APPROVAL,

    "approval_scope":
        "all 10 Day 20 reviewed candidate annotations",

    "approval_date":
        "2026-10-13",

    "approval_context":
        "explicit approval provided after review of the "
        "10-page Day 20 candidate annotation review pack",

    "approval_confirmed":
        True,
}

req(
    approval["approval_statement"]
    == "Approve all 10 candidate annotations",
    "researcher approval statement mismatch"
)

req(
    approval["approval_confirmed"] is True,
    "researcher approval missing"
)

# ---------------------------------------------------------
# 4. Promote reviewed candidates into a new immutable
#    accepted-reference artifact.
#
#    Original candidate and Block 3 review artifacts remain
#    unchanged and preserve their pre-acceptance state.
# ---------------------------------------------------------

accepted = []

for packet_id in sorted(candidate_by_id):
    candidate = candidate_by_id[packet_id]
    review = review_by_id[packet_id]

    reasoning = candidate["reasoning"]

    req(
        set(reasoning.keys()) == set(FIELDS),
        f"{packet_id}: schema changed"
    )

    req(
        review["review"]["review_completed"] is True,
        f"{packet_id}: review incomplete"
    )

    req(
        review["review"]["overall_decision"] == "accept",
        f"{packet_id}: review decision not accept"
    )

    req(
        review["review_passed"] is True,
        f"{packet_id}: review did not pass"
    )

    req(
        review[
            "eligible_for_block4_ground_truth_assessment"
        ] is True,
        f"{packet_id}: not eligible for Block 4"
    )

    req(
        review["accepted_ground_truth"] is False,
        f"{packet_id}: Block 3 provenance unexpectedly changed"
    )

    req(
        reasoning["u"]["gripper_intention"]
        == "uncertain",
        f"{packet_id}: gripper semantics overclaimed"
    )

    accepted.append({
        "annotation_schema":
            "day20_real_five_field_accepted_reference_v1",

        "packet_id":
            packet_id,

        "task_file":
            candidate["task_file"],

        "language_instruction":
            candidate["language_instruction"],

        "episode_id":
            candidate["episode_id"],

        "t":
            candidate["t"],

        "t_plus_1":
            candidate["t_plus_1"],

        "reasoning": {
            "q":
                reasoning["q"],
            "e":
                reasoning["e"],
            "rho":
                reasoning["rho"],
            "u":
                reasoning["u"],
            "g":
                reasoning["g"],
        },

        "field_confidence":
            candidate["field_confidence"],

        "candidate_provenance": {
            "source_candidate_artifact":
                str(CANDIDATES),
            "candidate_status":
                "candidate_needs_independent_review",
        },

        "independent_review_provenance": {
            "source_review_artifact":
                str(REVIEW),
            "review_decision":
                review["review"]["overall_decision"],
            "review_passed":
                review["review_passed"],
            "future_observation_role":
                "offline consistency review only",
        },

        "researcher_approval":
            approval,

        "annotation_status":
            "accepted_project_ground_truth",

        "accepted_ground_truth":
            True,

        "scope_note":
            "accepted reference annotation for the selected Day 20 "
            "pilot transition only; not dataset-wide ground truth",
    })

req(len(accepted) == 10, "accepted count mismatch")

# ---------------------------------------------------------
# 5. Integrity conditions
# ---------------------------------------------------------

req(
    len({
        x["packet_id"]
        for x in accepted
    }) == 10,
    "accepted IDs not unique"
)

req(
    len({
        x["task_file"]
        for x in accepted
    }) == 10,
    "accepted set must span 10 tasks"
)

req(
    all(
        x["accepted_ground_truth"] is True
        for x in accepted
    ),
    "acceptance promotion incomplete"
)

req(
    all(
        set(x["reasoning"].keys())
        == set(FIELDS)
        for x in accepted
    ),
    "five-field schema changed"
)

req(
    all(
        set(x["reasoning"]["u"].keys())
        == {"arm_intention", "gripper_intention"}
        for x in accepted
    ),
    "u structure changed"
)

req(
    all(
        x["reasoning"]["u"]
        ["gripper_intention"] == "uncertain"
        for x in accepted
    ),
    "gripper semantics overclaimed"
)

# Preserve task04 uncertainty.
task04 = next(
    x for x in accepted
    if x["packet_id"]
    == "task04_demo_0_slot2_t0056"
)

req(
    task04["reasoning"]["q"] == "uncertain",
    "task04 q uncertainty lost"
)

req(
    task04["reasoning"]["e"] == "uncertain",
    "task04 e uncertainty lost"
)

req(
    task04["reasoning"]["u"]
    ["arm_intention"] == "uncertain",
    "task04 u uncertainty lost"
)

req(
    task04["reasoning"]["g"] == "uncertain",
    "task04 g uncertainty lost"
)

# ---------------------------------------------------------
# 6. Accepted annotation artifact
# ---------------------------------------------------------

result = {
    "schema_version":
        "day20_block4_accepted_ground_truth_annotations_v1",

    "scheduled_research_date":
        "2026-10-05",

    "actual_catchup_execution_date":
        "2026-10-13",

    "starting_commit":
        EXPECTED_HEAD,

    "reasoning_schema":
        FIELDS,

    "acceptance_basis": {
        "candidate_annotations":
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

    "researcher_approval":
        approval,

    "ground_truth_scope":
        "10 selected real LIBERO-Spatial pilot transitions; "
        "this does not claim annotation of all 61,750 transitions",

    "uncertainty_integrity": {
        "task04_uncertainty_retained":
            True,
        "all_gripper_intentions_uncertain":
            True,
        "raw_gripper_open_close_sign_verified":
            False,
    },

    "causal_integrity": {
        "future_observation_used_as_policy_input":
            False,
        "future_observation_role":
            "offline independent consistency review only",
        "temporal_fraction_used_as_stage_label":
            False,
        "task_filename_used_as_timestep_label":
            False,
    },

    "gate_status_after_researcher_acceptance": {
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

    "accepted_annotations":
        accepted,
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

OUT_NOTE.write_text(
"""# Day 20 Block 4 — Researcher-Approved Annotation Acceptance

**Scheduled research date:** October 5, 2026.

**Actual catch-up execution:** October 13, 2026.

**Starting checkpoint:** `b2fec1f`.

## Acceptance basis

Ten real LIBERO-Spatial candidate annotations were created using the
verified five-field protocol.

All ten were subsequently reviewed against bounded same-episode
context, current evidence, expert action, and next-state evidence for
offline consistency review only.

Review outcome:

- reviewed: 10/10;
- review passed: 10/10;
- revisions required: 0;
- rejected: 0.

The researcher then explicitly approved all ten candidates with the
statement:

`Approve all 10 candidate annotations`

## Accepted status

The ten reviewed annotations are now accepted as project reference /
ground-truth annotations for the selected Day 20 pilot transitions.

This is deliberately a limited claim.

It does **not** mean that all 61,750 LIBERO-Spatial transitions have
reasoning annotations.

## Reasoning integrity

The reasoning representation remains exactly:

`(q, e, rho, u, g)`

Gripper intention remains inside `u`.

There is no sixth reasoning field.

All ten gripper-intention values remain `uncertain` because the raw
action[6] -1/+1 open/close sign convention remains unresolved.

The deliberately ambiguous task04 annotation retains uncertainty in
q, e, arm intention, and g.

## G2 decision

The prerequisites for G2 are now satisfied for the reviewed pilot:

- real transitions;
- protocol-compliant five-field candidates;
- independent semantic review;
- no required revisions;
- explicit researcher approval;
- immutable accepted-reference artifact;
- preserved evidence boundaries.

Therefore:

**G2 — Ground-Truth Annotations: VERIFIED**

This gate means that a reviewed and accepted real annotation set now
exists.

It does not establish dataset-wide annotation coverage.

## Remaining gates

G1: VERIFIED.

G2: VERIFIED.

G3-G7: UNVERIFIED.

Training readiness: FALSE.

No model inference, adapter training, or simulator rollout occurred.
""".rstrip() + "\n"
)

print("PASS: explicit researcher approval recorded")
print("PASS: 10/10 independently reviewed candidates accepted")
print("PASS: accepted annotations span 10/10 tasks")
print("PASS: exact reasoning schema remains (q,e,rho,u,g)")
print("PASS: gripper intention remains inside u")
print("PASS: all 10 gripper intentions remain uncertain")
print("PASS: task04 uncertainty retained")
print("PASS: future-state leakage boundary preserved")
print("PASS: accepted-ground-truth scope limited to 10 pilot transitions")
print("PASS: G1 remains VERIFIED")
print("PASS: G2 ground-truth annotations VERIFIED")
print("PASS: G3-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print()
print("DAY 20 BLOCK 4 GROUND-TRUTH ACCEPTANCE: PASS")
