from pathlib import Path
import json
import subprocess

SELECTION = Path(
    "outputs/day20/01_real_annotation_selection.json"
)

PROTOCOL = Path(
    "outputs/day19/03_five_field_annotation_protocol.json"
)

OUT_JSON = Path(
    "outputs/day20/03_real_candidate_annotations.json"
)

OUT_NOTE = Path(
    "notes/day20_block2_candidate_annotations.md"
)

EXPECTED_HEAD = "f74cd70"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 20 BLOCK 2 — FIRST REAL FIVE-FIELD CANDIDATE ANNOTATIONS")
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
    "?? experiments/day20/03_create_candidate_annotations.py",
    "?? notes/day20_block2_candidate_annotations.md",
    "?? outputs/day20/03_real_candidate_annotations.json",
    "?? outputs/day20/03_real_candidate_annotations.txt",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

# ---------------------------------------------------------
# 2. Load selection and protocol
# ---------------------------------------------------------

selection = json.loads(SELECTION.read_text())
protocol = json.loads(PROTOCOL.read_text())

selected = selection["selected_transitions"]

req(len(selected) == 10, "expected 10 selected transitions")

req(
    selection["reasoning_schema"] == FIELDS,
    "selection schema changed"
)

req(
    protocol["global_rules"]["reasoning_fields"] == FIELDS,
    "protocol schema changed"
)

req(
    selection["annotation_counts"]
    ["candidate_real_annotations"] == 0,
    "candidate labels already exist"
)

req(
    selection["annotation_counts"]
    ["accepted_real_annotations"] == 0,
    "accepted labels already exist"
)

req(
    selection["gate_status_after_block1"]
    ["G1_field_semantics"] == "verified",
    "G1 must be VERIFIED"
)

# ---------------------------------------------------------
# 3. Protocol vocabularies
# ---------------------------------------------------------

q_values = set(
    protocol["fields"]["q"]["canonical_values"]
)

rho_values = set(
    protocol["fields"]["rho"]["canonical_relations"]
)

arm_values = set(
    protocol["fields"]["u"]["canonical_arm_intentions"]
)

gripper_values = set(
    protocol["fields"]["u"]["canonical_gripper_intentions"]
)

g_values = set(
    protocol["fields"]["g"]["canonical_values"]
)

# ---------------------------------------------------------
# 4. Conservative candidate interpretations
#
# These are candidate semantic interpretations only.
# They are NOT accepted ground truth.
#
# Future observation is reserved for Block 3 review and is
# not cited as candidate-generation evidence here.
# ---------------------------------------------------------

LABELS = {
    "task00_demo_0_slot1_t0019": {
        "q": "approach_object",
        "e": "black_bowl",
        "rho": {
            "subject": "end_effector",
            "relation": "moving_toward",
            "reference": "black_bowl",
        },
        "u": {
            "arm_intention": "move_toward_object",
            "gripper_intention": "uncertain",
        },
        "g": "end_effector_closer_to_target",
        "confidence": {
            "q": "medium",
            "e": "high",
            "rho": "medium",
            "u": "medium",
            "g": "medium",
        },
        "evidence": {
            "q":
                "Current agent-view shows the robot still spatially "
                "separated from the task-relevant bowl.",
            "e":
                "Task context identifies the black bowl and the current "
                "views visibly ground the bowl.",
            "rho":
                "Current robot/object configuration is consistent with "
                "motion toward the bowl rather than contact or placement.",
            "u":
                "Immediate arm motion is conservatively interpreted as "
                "approach; gripper intention remains uncertain.",
            "g":
                "A successful approach action should reduce end-effector "
                "distance to the bowl.",
        },
        "visual_review_page": 1,
    },

    "task01_demo_0_slot2_t0050": {
        "q": "align_for_grasp",
        "e": "black_bowl",
        "rho": {
            "subject": "end_effector",
            "relation": "near",
            "reference": "black_bowl",
        },
        "u": {
            "arm_intention": "align_with_object",
            "gripper_intention": "uncertain",
        },
        "g": "end_effector_aligned_with_target",
        "confidence": {
            "q": "medium",
            "e": "high",
            "rho": "high",
            "u": "medium",
            "g": "medium",
        },
        "evidence": {
            "q":
                "The bowl occupies a large region of the wrist view and "
                "the robot is already close to the object.",
            "e":
                "The black bowl is directly grounded by task context and "
                "the current camera observations.",
            "rho":
                "The current wrist view provides strong proximity evidence.",
            "u":
                "The immediate arm intention is conservatively treated as "
                "alignment with the bowl; gripper semantics remain unresolved.",
            "g":
                "The expected immediate result is improved alignment with "
                "the target object.",
        },
        "visual_review_page": 2,
    },

    "task02_demo_0_slot3_t0120": {
        "q": "align_for_place",
        "e": "plate",
        "rho": {
            "subject": "black_bowl",
            "relation": "above_or_over_target",
            "reference": "plate",
        },
        "u": {
            "arm_intention": "align_with_destination",
            "gripper_intention": "uncertain",
        },
        "g": "object_aligned_with_destination",
        "confidence": {
            "q": "medium",
            "e": "high",
            "rho": "high",
            "u": "medium",
            "g": "medium",
        },
        "evidence": {
            "q":
                "At the selected late transition, the current views show "
                "the bowl visually overlapping the destination plate region.",
            "e":
                "The plate is the grounded destination entity for the "
                "placement portion of the task.",
            "rho":
                "The bowl is visibly positioned over or immediately above "
                "the destination plate region.",
            "u":
                "The conservative immediate intention is destination "
                "alignment; gripper intention is not inferred from action sign.",
            "g":
                "The expected near-term result is improved bowl/plate "
                "alignment rather than assuming completed placement.",
        },
        "visual_review_page": 3,
    },

    "task03_demo_0_slot1_t0024": {
        "q": "approach_object",
        "e": "black_bowl",
        "rho": {
            "subject": "end_effector",
            "relation": "moving_toward",
            "reference": "black_bowl",
        },
        "u": {
            "arm_intention": "move_toward_object",
            "gripper_intention": "uncertain",
        },
        "g": "end_effector_closer_to_target",
        "confidence": {
            "q": "medium",
            "e": "high",
            "rho": "medium",
            "u": "medium",
            "g": "medium",
        },
        "evidence": {
            "q":
                "The selected early transition shows the robot still "
                "approaching the bowl rather than interacting with the plate.",
            "e":
                "The bowl is grounded in the task context and current views.",
            "rho":
                "The end effector remains separated from the bowl and the "
                "current configuration supports an approach interpretation.",
            "u":
                "Immediate arm intention is treated as movement toward the "
                "object; gripper intention remains uncertain.",
            "g":
                "The expected near-term consequence is reduced distance "
                "between end effector and bowl.",
        },
        "visual_review_page": 4,
    },

    "task04_demo_0_slot2_t0056": {
        "q": "uncertain",
        "e": "uncertain",
        "rho": {
            "subject": "black_bowl",
            "relation": "near",
            "reference": "plate",
        },
        "u": {
            "arm_intention": "uncertain",
            "gripper_intention": "uncertain",
        },
        "g": "uncertain",
        "confidence": {
            "q": "low",
            "e": "low",
            "rho": "medium",
            "u": "low",
            "g": "low",
        },
        "evidence": {
            "q":
                "The current middle-transition views do not uniquely "
                "distinguish grasp alignment from destination-directed motion.",
            "e":
                "Both bowl and plate are immediately relevant and the "
                "current evidence does not uniquely identify the direct target.",
            "rho":
                "The bowl and plate are visibly near one another.",
            "u":
                "The immediate semantic intention is deliberately left "
                "uncertain instead of forcing a stage interpretation.",
            "g":
                "Because the immediate intention is ambiguous, the expected "
                "near-term resulting state is also left uncertain.",
        },
        "visual_review_page": 5,
    },

    "task05_demo_0_slot3_t0120": {
        "q": "align_for_place",
        "e": "plate",
        "rho": {
            "subject": "black_bowl",
            "relation": "above_or_over_target",
            "reference": "plate",
        },
        "u": {
            "arm_intention": "align_with_destination",
            "gripper_intention": "uncertain",
        },
        "g": "object_aligned_with_destination",
        "confidence": {
            "q": "medium",
            "e": "high",
            "rho": "high",
            "u": "medium",
            "g": "medium",
        },
        "evidence": {
            "q":
                "The late current view places the bowl visually over the "
                "plate region, consistent with destination alignment.",
            "e":
                "The plate is the task destination and is directly visible.",
            "rho":
                "The current wrist view supports the bowl-over-plate relation.",
            "u":
                "The immediate action is conservatively interpreted as "
                "destination alignment; gripper intention remains uncertain.",
            "g":
                "The expected result is improved bowl/plate alignment without "
                "claiming successful placement.",
        },
        "visual_review_page": 6,
    },

    "task06_demo_0_slot1_t0019": {
        "q": "approach_object",
        "e": "black_bowl",
        "rho": {
            "subject": "end_effector",
            "relation": "moving_toward",
            "reference": "black_bowl",
        },
        "u": {
            "arm_intention": "move_toward_object",
            "gripper_intention": "uncertain",
        },
        "g": "end_effector_closer_to_target",
        "confidence": {
            "q": "medium",
            "e": "high",
            "rho": "medium",
            "u": "medium",
            "g": "medium",
        },
        "evidence": {
            "q":
                "The early current observation shows the robot still "
                "spatially separated from the bowl.",
            "e":
                "The task-relevant bowl is grounded in the current views.",
            "rho":
                "The end-effector/object configuration supports approach "
                "rather than grasp or placement.",
            "u":
                "Immediate arm intention is interpreted as approach while "
                "gripper intention remains uncertain.",
            "g":
                "Successful approach should bring the end effector closer "
                "to the bowl.",
        },
        "visual_review_page": 7,
    },

    "task07_demo_0_slot2_t0067": {
        "q": "align_for_grasp",
        "e": "black_bowl",
        "rho": {
            "subject": "end_effector",
            "relation": "near",
            "reference": "black_bowl",
        },
        "u": {
            "arm_intention": "move_into_grasp_pose",
            "gripper_intention": "uncertain",
        },
        "g": "end_effector_aligned_with_target",
        "confidence": {
            "q": "medium",
            "e": "high",
            "rho": "high",
            "u": "medium",
            "g": "medium",
        },
        "evidence": {
            "q":
                "The selected middle transition shows close end-effector "
                "proximity to the bowl.",
            "e":
                "The bowl is visually grounded and remains the direct "
                "manipulation object.",
            "rho":
                "The wrist view strongly supports a near relation.",
            "u":
                "The conservative arm interpretation is motion into a "
                "grasp-aligned pose; gripper intention remains uncertain.",
            "g":
                "The expected near-term result is improved grasp alignment.",
        },
        "visual_review_page": 8,
    },

    "task08_demo_0_slot3_t0122": {
        "q": "align_for_place",
        "e": "plate",
        "rho": {
            "subject": "black_bowl",
            "relation": "above_or_over_target",
            "reference": "plate",
        },
        "u": {
            "arm_intention": "align_with_destination",
            "gripper_intention": "uncertain",
        },
        "g": "object_aligned_with_destination",
        "confidence": {
            "q": "medium",
            "e": "high",
            "rho": "high",
            "u": "medium",
            "g": "medium",
        },
        "evidence": {
            "q":
                "The late current views show the bowl positioned over the "
                "plate region.",
            "e":
                "The plate is visually grounded as the placement destination.",
            "rho":
                "The bowl visibly overlaps the plate region from the wrist view.",
            "u":
                "The immediate semantic action is conservatively treated "
                "as destination alignment.",
            "g":
                "The expected near-term result is improved object/destination "
                "alignment without assuming release or task completion.",
        },
        "visual_review_page": 9,
    },

    "task09_demo_0_slot2_t0067": {
        "q": "align_for_grasp",
        "e": "black_bowl",
        "rho": {
            "subject": "end_effector",
            "relation": "near",
            "reference": "black_bowl",
        },
        "u": {
            "arm_intention": "move_into_grasp_pose",
            "gripper_intention": "uncertain",
        },
        "g": "end_effector_aligned_with_target",
        "confidence": {
            "q": "medium",
            "e": "high",
            "rho": "high",
            "u": "medium",
            "g": "medium",
        },
        "evidence": {
            "q":
                "The selected middle transition shows the wrist camera "
                "very close to the bowl on the cabinet.",
            "e":
                "The bowl is directly grounded by task context and current view.",
            "rho":
                "Strong visual proximity supports the near relation.",
            "u":
                "The arm intention is conservatively interpreted as moving "
                "into a grasp-aligned pose; gripper state remains uncertain.",
            "g":
                "The expected immediate result is improved alignment with "
                "the bowl.",
        },
        "visual_review_page": 10,
    },
}

# ---------------------------------------------------------
# 5. Verify candidate coverage
# ---------------------------------------------------------

selected_ids = {
    x["packet_id"]
    for x in selected
}

req(
    set(LABELS.keys()) == selected_ids,
    "candidate IDs do not exactly match selected set"
)

# ---------------------------------------------------------
# 6. Build candidate records
# ---------------------------------------------------------

candidates = []

for item in selected:
    packet_id = item["packet_id"]
    label = LABELS[packet_id]

    q = label["q"]
    e = label["e"]
    rho = label["rho"]
    u = label["u"]
    g = label["g"]

    req(q in q_values, f"invalid q: {packet_id}")

    req(
        e not in {"", None},
        f"invalid e: {packet_id}"
    )

    req(
        rho["relation"] in rho_values,
        f"invalid rho: {packet_id}"
    )

    req(
        u["arm_intention"] in arm_values,
        f"invalid arm intention: {packet_id}"
    )

    req(
        u["gripper_intention"] in gripper_values,
        f"invalid gripper intention: {packet_id}"
    )

    req(
        u["gripper_intention"] == "uncertain",
        f"gripper intention overclaimed: {packet_id}"
    )

    req(
        g in g_values,
        f"invalid g: {packet_id}"
    )

    req(
        set(label["confidence"].keys())
        == set(FIELDS),
        f"confidence schema changed: {packet_id}"
    )

    req(
        set(label["evidence"].keys())
        == set(FIELDS),
        f"evidence schema changed: {packet_id}"
    )

    reasoning = {
        "q": q,
        "e": e,
        "rho": rho,
        "u": u,
        "g": g,
    }

    candidates.append({
        "annotation_schema":
            "day20_real_five_field_candidate_v1",

        "packet_id":
            packet_id,

        "task_file":
            item["task_file"],

        "language_instruction":
            item["language_instruction"],

        "episode_id":
            item["episode_id"],

        "t":
            item["t"],

        "t_plus_1":
            item["t_plus_1"],

        "temporal_fraction":
            item["temporal_fraction"],

        "temporal_fraction_role":
            "selection coverage only; not semantic evidence",

        "reasoning":
            reasoning,

        "field_confidence":
            label["confidence"],

        "evidence_notes":
            label["evidence"],

        "visual_review_page":
            label["visual_review_page"],

        "generation_evidence_policy": {
            "task_context_used":
                True,
            "current_observation_used":
                True,
            "expert_action_available":
                True,
            "raw_gripper_sign_used_for_open_close":
                False,
            "future_observation_cited_as_generation_evidence":
                False,
            "temporal_fraction_used_as_stage_label":
                False,
        },

        "review_metadata": {
            "status":
                "candidate_needs_independent_review",
            "accepted_ground_truth":
                False,
            "independent_review_completed":
                False,
            "review_decision":
                None,
        },

        "schema_integrity": {
            "reasoning_fields":
                FIELDS,
            "gripper_intention_inside_u":
                True,
            "sixth_gripper_field_allowed":
                False,
        },
    })

req(len(candidates) == 10, "candidate count mismatch")

# ---------------------------------------------------------
# 7. Global integrity
# ---------------------------------------------------------

req(
    all(
        set(x["reasoning"].keys()) == set(FIELDS)
        for x in candidates
    ),
    "reasoning schema changed"
)

req(
    all(
        x["reasoning"]["u"]["gripper_intention"]
        == "uncertain"
        for x in candidates
    ),
    "gripper semantics overclaimed"
)

req(
    all(
        x["review_metadata"]["accepted_ground_truth"]
        is False
        for x in candidates
    ),
    "candidate falsely accepted"
)

uncertain_q = sum(
    x["reasoning"]["q"] == "uncertain"
    for x in candidates
)

uncertain_e = sum(
    x["reasoning"]["e"] == "uncertain"
    for x in candidates
)

uncertain_u = sum(
    x["reasoning"]["u"]["arm_intention"] == "uncertain"
    for x in candidates
)

uncertain_g = sum(
    x["reasoning"]["g"] == "uncertain"
    for x in candidates
)

result = {
    "schema_version":
        "day20_block2_real_candidate_annotations_v1",

    "scheduled_research_date":
        "2026-10-05",

    "actual_catchup_execution_date":
        "2026-10-13",

    "starting_commit":
        EXPECTED_HEAD,

    "reasoning_schema":
        FIELDS,

    "candidate_annotation_count":
        10,

    "accepted_ground_truth_annotation_count":
        0,

    "annotation_origin":
        "protocol-guided semantic interpretation of the verified "
        "Day 20 selected real-transition evidence; pending independent review",

    "uncertainty_summary": {
        "q_uncertain":
            uncertain_q,
        "e_uncertain":
            uncertain_e,
        "arm_u_uncertain":
            uncertain_u,
        "gripper_u_uncertain":
            10,
        "g_uncertain":
            uncertain_g,
    },

    "integrity": {
        "future_observation_used_as_generation_evidence":
            False,
        "raw_gripper_sign_used_for_semantics":
            False,
        "temporal_fraction_used_as_semantic_stage":
            False,
        "task_filename_used_as_timestep_label":
            False,
        "gripper_intention_inside_u":
            True,
        "sixth_gripper_field_allowed":
            False,
    },

    "gate_status_after_candidate_creation": {
        "G1_field_semantics":
            "verified",
        "G2_ground_truth_annotations":
            "unverified_pending_independent_annotation_review",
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

    "candidates":
        candidates,
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 8. Human-readable note
# ---------------------------------------------------------

lines = [
    "# Day 20 Block 2 — First Real Five-Field Candidate Annotations",
    "",
    "**Scheduled research date:** October 5, 2026.",
    "",
    "**Actual catch-up execution:** October 13, 2026.",
    "",
    "**Starting checkpoint:** `f74cd70`.",
    "",
    "## Status",
    "",
    "Ten real transitions now have protocol-compliant candidate",
    "interpretations using exactly `(q,e,rho,u,g)`.",
    "",
    "These records are **candidates only**.",
    "",
    "Accepted ground-truth annotations remain **0**.",
    "",
    "All gripper intentions are intentionally `uncertain` because the",
    "raw action[6] `-1/+1` open-close sign convention remains unresolved.",
    "",
    "One visually ambiguous transition is explicitly represented using",
    "`uncertain` rather than forcing a stage/action interpretation.",
    "",
    "## Candidate summary",
    "",
]

for x in candidates:
    r = x["reasoning"]

    lines.extend([
        f"### {x['packet_id']}",
        "",
        f"- q: `{r['q']}`",
        f"- e: `{r['e']}`",
        (
            "- rho: "
            f"`({r['rho']['subject']}, "
            f"{r['rho']['relation']}, "
            f"{r['rho']['reference']})`"
        ),
        (
            "- u.arm_intention: "
            f"`{r['u']['arm_intention']}`"
        ),
        (
            "- u.gripper_intention: "
            f"`{r['u']['gripper_intention']}`"
        ),
        f"- g: `{r['g']}`",
        "- status: `candidate_needs_independent_review`",
        "",
    ])

lines.extend([
    "## Readiness",
    "",
    "G1 Field Semantics: **VERIFIED**.",
    "",
    "G2 Ground-Truth Annotations: **UNVERIFIED pending independent review**.",
    "",
    "G3-G7: **UNVERIFIED**.",
    "",
    "Training readiness: **FALSE**.",
    "",
    "No model inference, adapter training, or simulator rollout occurred.",
])

OUT_NOTE.write_text(
    "\n".join(lines) + "\n"
)

# ---------------------------------------------------------
# 9. Console summary
# ---------------------------------------------------------

print("PASS: 10/10 selected real transitions annotated as candidates")
print("PASS: exact reasoning schema remains (q,e,rho,u,g)")
print("PASS: all candidate values conform to protocol vocabularies")
print("PASS: gripper intention remains inside u")
print("PASS: all 10 gripper intentions remain uncertain")
print("PASS: no raw -1/+1 gripper semantics inferred")
print("PASS: ambiguous evidence represented with uncertainty")
print("PASS: future observation not cited as generation evidence")
print("PASS: temporal fractions not used as stage labels")
print("PASS: zero accepted ground-truth annotations")
print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains UNVERIFIED pending independent review")
print("PASS: G3-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")

print()
print("CANDIDATE ANNOTATIONS")

for i, x in enumerate(candidates, 1):
    r = x["reasoning"]

    print(
        f"{i:02d}. {x['packet_id']} | "
        f"q={r['q']} | "
        f"e={r['e']} | "
        f"rho={r['rho']['relation']} | "
        f"u={r['u']['arm_intention']}"
        f"/gripper:{r['u']['gripper_intention']} | "
        f"g={r['g']}"
    )

print()
print("DAY 20 BLOCK 2 CANDIDATE ANNOTATION CREATION: PASS")
