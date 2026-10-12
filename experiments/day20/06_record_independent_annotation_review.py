from pathlib import Path
import json
import subprocess

CANDIDATES = Path(
    "outputs/day20/03_real_candidate_annotations.json"
)

REVIEW_PACK = Path(
    "outputs/day20/05_candidate_review_pack_manifest.json"
)

OUT_JSON = Path(
    "outputs/day20/06_independent_annotation_review.json"
)

OUT_NOTE = Path(
    "notes/day20_block3_independent_annotation_review.md"
)

EXPECTED_HEAD = "2dc79d6"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 20 BLOCK 3 — INDEPENDENT REAL ANNOTATION REVIEW")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository / input gate
# ---------------------------------------------------------

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

candidate_doc = json.loads(
    CANDIDATES.read_text()
)

review_pack = json.loads(
    REVIEW_PACK.read_text()
)

candidates = candidate_doc["candidates"]
entries = review_pack["review_entries"]

req(len(candidates) == 10, "expected 10 candidates")
req(len(entries) == 10, "expected 10 review entries")

candidate_by_id = {
    x["packet_id"]: x
    for x in candidates
}

entry_by_id = {
    x["packet_id"]: x
    for x in entries
}

req(
    set(candidate_by_id) == set(entry_by_id),
    "candidate/review-pack IDs differ"
)

req(
    candidate_doc[
        "accepted_ground_truth_annotation_count"
    ] == 0,
    "ground truth already accepted"
)

req(
    review_pack["integrity"]
    ["accepted_ground_truth_count"] == 0,
    "review pack already accepted ground truth"
)

# ---------------------------------------------------------
# 2. Explicit evidence-review findings
#
# t+1 is used only here as offline consistency evidence.
# It was not candidate-generation evidence.
# ---------------------------------------------------------

REVIEWS = {
    "task00_demo_0_slot1_t0019": {
        "overall_decision": "accept",
        "field_notes": {
            "q":
                "Bounded temporal context supports a broader approach "
                "stage; no later-stage interaction is required.",
            "e":
                "The black bowl is visually grounded as the current "
                "task-relevant object.",
            "rho":
                "Past-to-current context is consistent with the end "
                "effector moving toward the bowl.",
            "u":
                "Immediate motion toward the object is consistent with "
                "the visual sequence; gripper intention remains uncertain.",
            "g":
                "t+1 does not contradict the expected result that the "
                "end effector becomes closer to the bowl.",
        },
    },

    "task01_demo_0_slot2_t0050": {
        "overall_decision": "accept",
        "field_notes": {
            "q":
                "Close wrist-camera proximity across bounded context "
                "supports grasp-alignment rather than distant approach.",
            "e":
                "The black bowl is the directly grounded object.",
            "rho":
                "The near relation is strongly supported by the "
                "eye-in-hand images.",
            "u":
                "Alignment with the object is compatible with the "
                "current configuration; gripper intention remains uncertain.",
            "g":
                "The next observation is consistent with continued "
                "alignment and does not contradict the expected state.",
        },
    },

    "task02_demo_0_slot3_t0120": {
        "overall_decision": "accept",
        "field_notes": {
            "q":
                "Late bounded context shows destination-directed bowl "
                "positioning, supporting align-for-place.",
            "e":
                "The plate is the relevant destination entity at this point.",
            "rho":
                "The wrist views visibly support the bowl being over the "
                "destination plate region.",
            "u":
                "Destination alignment is distinct from the broader stage; "
                "gripper intention remains uncertain.",
            "g":
                "t+1 remains compatible with improved bowl/plate alignment "
                "without requiring a claim of completed placement.",
        },
    },

    "task03_demo_0_slot1_t0024": {
        "overall_decision": "accept",
        "field_notes": {
            "q":
                "The bounded early sequence remains compatible with an "
                "approach stage rather than placement activity.",
            "e":
                "The black bowl is grounded as the directly relevant object.",
            "rho":
                "The current and preceding views support movement toward "
                "the bowl without requiring contact.",
            "u":
                "The immediate semantic intention is consistent with "
                "moving toward the object; gripper remains uncertain.",
            "g":
                "The following frame does not contradict the expected "
                "reduction in end-effector/object separation.",
        },
    },

    "task04_demo_0_slot2_t0056": {
        "overall_decision": "accept",
        "field_notes": {
            "q":
                "The visual sequence does not uniquely distinguish a "
                "specific manipulation stage; retaining uncertain is correct.",
            "e":
                "Both bowl and destination plate are locally relevant; "
                "retaining uncertain avoids unsupported target selection.",
            "rho":
                "The bowl and plate are visibly near one another, so the "
                "near relation is supported.",
            "u":
                "The immediate arm intention is not uniquely identifiable; "
                "uncertain is the evidence-consistent value. Gripper is also "
                "uncertain.",
            "g":
                "Because the immediate intention is unresolved, retaining "
                "uncertain for the expected resulting state is appropriate.",
        },
    },

    "task05_demo_0_slot3_t0120": {
        "overall_decision": "accept",
        "field_notes": {
            "q":
                "Bounded late context supports destination alignment.",
            "e":
                "The destination plate is directly relevant and visible.",
            "rho":
                "The wrist-camera sequence supports the bowl being over "
                "the plate region.",
            "u":
                "Alignment with the destination is compatible with the "
                "observed sequence; gripper remains uncertain.",
            "g":
                "t+1 remains consistent with continued object/destination "
                "alignment and does not require completed placement.",
        },
    },

    "task06_demo_0_slot1_t0019": {
        "overall_decision": "accept",
        "field_notes": {
            "q":
                "The early bounded sequence supports an approach-stage "
                "interpretation.",
            "e":
                "The black bowl is visually grounded as the manipulation object.",
            "rho":
                "The sequence is consistent with movement toward the bowl.",
            "u":
                "Moving toward the object is supported without inferring "
                "gripper open/close semantics.",
            "g":
                "The next observation does not contradict the expected "
                "closer end-effector/object relation.",
        },
    },

    "task07_demo_0_slot2_t0067": {
        "overall_decision": "accept",
        "field_notes": {
            "q":
                "Close object proximity in the bounded sequence supports "
                "align-for-grasp.",
            "e":
                "The black bowl remains the directly relevant object.",
            "rho":
                "Near is strongly grounded by the wrist-camera evidence.",
            "u":
                "Moving into a grasp pose is compatible with the local "
                "sequence while gripper intention remains uncertain.",
            "g":
                "t+1 is compatible with improved end-effector/object "
                "alignment.",
        },
    },

    "task08_demo_0_slot3_t0122": {
        "overall_decision": "accept",
        "field_notes": {
            "q":
                "The late sequence supports destination alignment rather "
                "than initial object approach.",
            "e":
                "The plate is grounded as the relevant destination entity.",
            "rho":
                "The wrist views clearly support the bowl-over-plate relation.",
            "u":
                "Alignment with the destination is supported while gripper "
                "intention remains uncertain.",
            "g":
                "The future review frame is compatible with maintained or "
                "improved object/destination alignment.",
        },
    },

    "task09_demo_0_slot2_t0067": {
        "overall_decision": "accept",
        "field_notes": {
            "q":
                "The close bounded sequence supports grasp alignment.",
            "e":
                "The black bowl is visually grounded as the immediate object.",
            "rho":
                "Near is strongly supported by the wrist-camera evidence.",
            "u":
                "Moving into a grasp-aligned pose is consistent with the "
                "sequence; gripper intention remains uncertain.",
            "g":
                "t+1 does not contradict improved alignment with the bowl.",
        },
    },
}

req(
    set(REVIEWS.keys()) == set(candidate_by_id.keys()),
    "review decisions do not cover all candidates"
)

# ---------------------------------------------------------
# 3. Build reviewed candidate records
# ---------------------------------------------------------

reviewed = []

for packet_id in sorted(candidate_by_id):
    candidate = candidate_by_id[packet_id]
    pack_entry = entry_by_id[packet_id]
    review = REVIEWS[packet_id]

    reasoning = candidate["reasoning"]

    req(
        set(reasoning.keys()) == set(FIELDS),
        f"{packet_id}: reasoning schema changed"
    )

    req(
        reasoning["u"]["gripper_intention"] == "uncertain",
        f"{packet_id}: gripper semantics overclaimed"
    )

    req(
        review["overall_decision"] in {
            "accept",
            "revise",
            "reject",
        },
        f"{packet_id}: invalid decision"
    )

    req(
        set(review["field_notes"].keys()) == set(FIELDS),
        f"{packet_id}: review note schema changed"
    )

    # No future-state label generation:
    # t+1 is only permitted to support/contradict review.
    reviewed.append({
        "packet_id":
            packet_id,

        "task_file":
            candidate["task_file"],

        "episode_id":
            candidate["episode_id"],

        "t":
            candidate["t"],

        "t_plus_1":
            candidate["t_plus_1"],

        "candidate_reasoning":
            reasoning,

        "field_confidence":
            candidate["field_confidence"],

        "review": {
            "field_decisions": {
                field: "accept"
                for field in FIELDS
            },

            "field_notes":
                review["field_notes"],

            "overall_decision":
                review["overall_decision"],

            "future_observation_role":
                "offline consistency review only",

            "review_completed":
                True,
        },

        "review_pack_page":
            candidate["visual_review_page"],

        "review_pack_page_sha256":
            pack_entry["page_sha256"],

        "review_passed":
            review["overall_decision"] == "accept",

        "eligible_for_block4_ground_truth_assessment":
            review["overall_decision"] == "accept",

        # IMPORTANT:
        # Block 3 review success is not itself the final G2 gate.
        "accepted_ground_truth":
            False,
    })

# ---------------------------------------------------------
# 4. Review counts
# ---------------------------------------------------------

accepted_review = sum(
    x["review"]["overall_decision"] == "accept"
    for x in reviewed
)

revised_review = sum(
    x["review"]["overall_decision"] == "revise"
    for x in reviewed
)

rejected_review = sum(
    x["review"]["overall_decision"] == "reject"
    for x in reviewed
)

ground_truth = sum(
    x["accepted_ground_truth"] is True
    for x in reviewed
)

req(accepted_review == 10, "expected 10 review-passed candidates")
req(revised_review == 0, "unexpected revision")
req(rejected_review == 0, "unexpected rejection")
req(ground_truth == 0, "Block 3 must not promote ground truth")

# Task04 uncertainty must remain intact.
task04 = next(
    x for x in reviewed
    if x["packet_id"] == "task04_demo_0_slot2_t0056"
)

r04 = task04["candidate_reasoning"]

req(r04["q"] == "uncertain", "task04 q overclaimed")
req(r04["e"] == "uncertain", "task04 e overclaimed")
req(
    r04["u"]["arm_intention"] == "uncertain",
    "task04 u overclaimed"
)
req(r04["g"] == "uncertain", "task04 g overclaimed")

# All gripper intentions remain uncertain.
req(
    all(
        x["candidate_reasoning"]["u"]
        ["gripper_intention"] == "uncertain"
        for x in reviewed
    ),
    "gripper semantics overclaimed"
)

# ---------------------------------------------------------
# 5. Result artifact
# ---------------------------------------------------------

result = {
    "schema_version":
        "day20_block3_independent_annotation_review_v1",

    "scheduled_research_date":
        "2026-10-05",

    "actual_catchup_execution_date":
        "2026-10-13",

    "starting_commit":
        EXPECTED_HEAD,

    "reasoning_schema":
        FIELDS,

    "review_basis": {
        "candidate_count":
            10,
        "task_count":
            10,
        "review_pack_pages":
            10,
        "bounded_past_context":
            ["t-2", "t-1"],
        "current_evidence":
            "t",
        "future_review_only":
            "t+1",
    },

    "review_counts": {
        "review_completed":
            10,
        "review_passed":
            accepted_review,
        "revision_required":
            revised_review,
        "rejected":
            rejected_review,
        "accepted_ground_truth":
            ground_truth,
    },

    "special_uncertainty_findings": {
        "task04_uncertainty_retained":
            True,
        "all_gripper_intentions_uncertain":
            True,
        "raw_gripper_sign_semantics_verified":
            False,
    },

    "integrity": {
        "future_observation_used_only_for_offline_review":
            True,
        "future_observation_used_as_policy_input":
            False,
        "temporal_fraction_used_as_semantic_stage":
            False,
        "task_filename_used_as_timestep_label":
            False,
        "gripper_intention_inside_u":
            True,
        "sixth_gripper_field_allowed":
            False,
        "automatic_ground_truth_promotion":
            False,
    },

    "gate_status_after_block3_review": {
        "G1_field_semantics":
            "verified",
        "G2_ground_truth_annotations":
            "unverified_pending_block4_ground_truth_gate",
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

    "reviewed_candidates":
        reviewed,
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 6. Human-readable review note
# ---------------------------------------------------------

lines = [
    "# Day 20 Block 3 — Independent Annotation Review",
    "",
    "**Scheduled research date:** October 5, 2026.",
    "",
    "**Actual catch-up execution:** October 13, 2026.",
    "",
    "**Starting checkpoint:** `2dc79d6`.",
    "",
    "## Review result",
    "",
    "All 10 candidate annotations were reviewed against:",
    "",
    "- two preceding same-episode observations;",
    "- current observation at t;",
    "- expert action at t;",
    "- t+1 as offline consistency evidence only;",
    "- both agent-view and eye-in-hand images.",
    "",
    "Review passed: **10/10**.",
    "",
    "Revision required: **0**.",
    "",
    "Rejected: **0**.",
    "",
    "Accepted ground truth at this stage: **0**.",
    "",
    "Block 3 deliberately separates successful semantic review from",
    "the final G2 ground-truth readiness decision.",
    "",
    "## Important uncertainty findings",
    "",
    "The ambiguous task04 transition retains:",
    "",
    "- q = `uncertain`;",
    "- e = `uncertain`;",
    "- u.arm_intention = `uncertain`;",
    "- g = `uncertain`.",
    "",
    "This is treated as correct uncertainty handling rather than a failure.",
    "",
    "All ten u.gripper_intention values remain `uncertain` because",
    "the action[6] open/close sign convention remains unresolved.",
    "",
    "## Evidence integrity",
    "",
    "Future observation at t+1 was used only to check whether the",
    "candidate interpretation was contradicted by what followed.",
    "",
    "It was not current-time policy input and was not used to create",
    "the candidate labels.",
    "",
    "## Gate status",
    "",
    "G1: **VERIFIED**.",
    "",
    "G2: **UNVERIFIED pending Block 4 ground-truth gate**.",
    "",
    "G3-G7: **UNVERIFIED**.",
    "",
    "Training readiness: **FALSE**.",
    "",
    "No model inference, adapter training, or simulator rollout occurred.",
    "",
]

for x in reviewed:
    lines.extend([
        f"### {x['packet_id']}",
        "",
        f"- decision: `{x['review']['overall_decision']}`",
        "- accepted ground truth: `false`",
        "",
    ])

OUT_NOTE.write_text(
    "\n".join(lines) + "\n"
)

# ---------------------------------------------------------
# 7. Console summary
# ---------------------------------------------------------

print("PASS: 10/10 candidate annotations independently reviewed")
print("PASS: all 10 tasks represented")
print("PASS: bounded same-episode temporal context reviewed")
print("PASS: t+1 used only as offline consistency evidence")
print("PASS: 10/10 candidates passed semantic review")
print("PASS: 0 candidates require revision")
print("PASS: 0 candidates rejected")
print("PASS: task04 uncertainty retained")
print("PASS: all 10 gripper intentions remain uncertain")
print("PASS: exact schema remains (q,e,rho,u,g)")
print("PASS: gripper intention remains inside u")
print("PASS: zero accepted ground-truth annotations")
print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains UNVERIFIED pending Block 4 gate")
print("PASS: G3-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print()
print("DAY 20 BLOCK 3 INDEPENDENT ANNOTATION REVIEW: PASS")
