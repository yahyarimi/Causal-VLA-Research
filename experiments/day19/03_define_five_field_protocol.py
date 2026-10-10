from pathlib import Path
import json
import subprocess

AUDIT = Path(
    "outputs/day19/01_annotation_evidence_audit.json"
)

OUT_JSON = Path(
    "outputs/day19/03_five_field_annotation_protocol.json"
)

OUT_NOTE = Path(
    "notes/day19_block2_five_field_annotation_protocol.md"
)

EXPECTED_HEAD = "152ef9c"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 19 BLOCK 2 — FORMAL FIVE-FIELD ANNOTATION PROTOCOL")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository / prior evidence gate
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
    "?? experiments/day19/03_define_five_field_protocol.py",
    "?? outputs/day19/03_five_field_annotation_protocol.txt",
    "?? outputs/day19/03_five_field_annotation_protocol.json",
    "?? notes/day19_block2_five_field_annotation_protocol.md",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

audit = json.loads(AUDIT.read_text())

req(
    audit["reasoning_fields"] == FIELDS,
    "five-field schema changed"
)

req(
    audit["annotation_status"]
    ["accepted_real_reasoning_annotations"] == 0,
    "real annotations already accepted"
)

req(
    all(
        v == "unverified"
        for v in audit["gate_status"].values()
    ),
    "gate already promoted"
)

# ---------------------------------------------------------
# 2. Global annotation principles
# ---------------------------------------------------------

global_rules = {
    "reasoning_fields": FIELDS,

    "annotation_unit":
        "one valid within-episode transition at timestep t",

    "transition_form":
        "observation_t -> expert_action_t -> observation_(t+1)",

    "task_context_role":
        "language instruction provides task-level context only; "
        "it must not be copied as timestep-level reasoning",

    "current_time_policy_evidence": [
        "language instruction as task context",
        "agentview_rgb_t",
        "eye_in_hand_rgb_t",
        "ee_pos_t",
        "ee_ori_t",
        "ee_states_t",
        "gripper_states_t",
        "joint_states_t",
    ],

    "offline_annotation_evidence": [
        "expert_action_t",
        "observation_(t+1)",
        "reward_t",
        "done_t",
        "within-episode neighboring transitions",
    ],

    "future_state_rule":
        "observation_(t+1) may be used for offline validation or "
        "review of g, but may not be exposed as current-time policy input",

    "temporal_context_rule":
        "neighboring transitions may be inspected only within the same "
        "demonstration episode",

    "uncertainty_rule":
        "if evidence is insufficient or conflicting, use an explicit "
        "unknown/uncertain value rather than inventing a label",

    "ground_truth_rule":
        "protocol-compliant candidate annotations are not accepted "
        "ground truth until the required review stage is completed",

    "gripper_rule":
        "gripper intention is represented inside u; there is no sixth "
        "reasoning field",

    "raw_gripper_sign_rule":
        "do not map action[6] = -1/+1 to open/close until the sign "
        "convention is independently established",
}

# ---------------------------------------------------------
# 3. q — current subtask/stage
# ---------------------------------------------------------

q = {
    "name": "q",
    "meaning": "current subtask or manipulation stage",

    "question":
        "What stage of the manipulation task is the demonstrator "
        "currently executing at timestep t?",

    "allowed_evidence": [
        "task-level language instruction",
        "current visual observation",
        "current proprioceptive observation",
        "expert action_t",
        "same-episode local temporal context",
    ],

    "prohibited_evidence_use": [
        "copying the whole task instruction as q",
        "using the task filename itself as q",
        "using the BDDL goal directly as q",
        "assigning a stage from future task completion alone",
    ],

    "canonical_values": [
        "approach_object",
        "align_for_grasp",
        "grasp_object",
        "lift_object",
        "transport_object",
        "align_for_place",
        "place_object",
        "release_object",
        "retreat_or_stabilize",
        "uncertain",
    ],

    "boundary_rule":
        "q changes only when the dominant manipulation stage changes; "
        "minor motion variations do not create new stages",

    "uncertainty_rule":
        "use uncertain when the transition lies near a stage boundary "
        "and available evidence does not support a unique stage",

    "distinction_from_u":
        "q describes the broader current task stage; u describes the "
        "immediate action intention at timestep t",
}

# ---------------------------------------------------------
# 4. e — currently relevant entity
# ---------------------------------------------------------

e = {
    "name": "e",
    "meaning":
        "entity that is the direct semantic target or reference of the "
        "current manipulation intention",

    "question":
        "Which physical entity is most directly relevant to the "
        "current intended action?",

    "allowed_evidence": [
        "task-level language instruction for candidate entity identities",
        "current agent-view RGB",
        "current eye-in-hand RGB",
        "same-episode local temporal context",
    ],

    "prohibited_evidence_use": [
        "assuming an entity solely from the HDF5 filename",
        "inventing an object that is not grounded in task context "
        "or current visual evidence",
        "automatically setting e to the manipulated object for every stage",
    ],

    "selection_rule":
        "select the entity most directly targeted by u at timestep t; "
        "for object acquisition this may be the manipulated object, "
        "while placement alignment may make the destination/support "
        "entity the direct target",

    "representation_rule":
        "use a normalized semantic entity name grounded in the task "
        "and observation, not a file-system identifier",

    "special_values": [
        "none",
        "uncertain",
    ],

    "uncertainty_rule":
        "use uncertain when multiple visible entities are plausible "
        "and the current intention does not uniquely disambiguate them",
}

# ---------------------------------------------------------
# 5. rho — task-relevant spatial relation
# ---------------------------------------------------------

rho = {
    "name": "rho",
    "meaning":
        "task-relevant spatial or interaction relation that explains "
        "the current action intention",

    "question":
        "What spatial or interaction relation between relevant entities "
        "is important for the current transition?",

    "representation":
        {
            "subject": "semantic entity or end effector",
            "relation": "canonical relation",
            "reference": "semantic entity or task destination",
        },

    "canonical_relations": [
        "separated",
        "near",
        "aligned_for_interaction",
        "contact",
        "held_by_gripper",
        "moving_toward",
        "above_or_over_target",
        "supported_by",
        "at_destination",
        "uncertain",
    ],

    "allowed_evidence": [
        "current agent-view RGB",
        "current eye-in-hand RGB",
        "current end-effector state",
        "current gripper state",
        "task-level language context",
        "same-episode local temporal context",
    ],

    "prohibited_evidence_use": [
        "treating a task-level initial relation as automatically true "
        "at every timestep",
        "using unverified coordinate-axis semantics for left/right/front/behind",
        "claiming precise geometric relations not supported by available evidence",
        "using observation_(t+1) as if it were current observation_t",
    ],

    "coordinate_frame_rule":
        "axis-specific relations such as left/right/front/behind are "
        "not permitted until their coordinate frame is independently pinned",

    "uncertainty_rule":
        "use uncertain when the relevant spatial relation cannot be "
        "reliably established from current evidence",
}

# ---------------------------------------------------------
# 6. u — immediate action intention
# ---------------------------------------------------------

u = {
    "name": "u",
    "meaning":
        "immediate semantic action intention at timestep t, including "
        "gripper intention",

    "question":
        "What immediate manipulation action is the demonstrator "
        "intending to perform now?",

    "representation": {
        "arm_intention": "canonical immediate arm/manipulation intention",
        "gripper_intention":
            "open, close, hold, or uncertain when evidence supports it",
    },

    "canonical_arm_intentions": [
        "move_toward_object",
        "align_with_object",
        "move_into_grasp_pose",
        "secure_object",
        "lift",
        "transport_toward_destination",
        "align_with_destination",
        "lower_or_place",
        "release_and_withdraw",
        "hold_or_stabilize",
        "uncertain",
    ],

    "canonical_gripper_intentions": [
        "open",
        "close",
        "hold",
        "uncertain",
    ],

    "allowed_evidence": [
        "current observation_t",
        "expert action_t",
        "task-level language context",
        "same-episode local temporal context",
    ],

    "gripper_intention_rule":
        "gripper intention belongs inside u and must never be represented "
        "as an additional sixth reasoning field",

    "gripper_sign_rule":
        "raw action[6] sign alone cannot determine open versus close "
        "until the LIBERO/robosuite sign convention is independently verified",

    "gripper_state_rule":
        "open/close intention may be assigned only when supported by "
        "reviewed state/visual/temporal evidence; otherwise use uncertain",

    "prohibited_evidence_use": [
        "equating raw continuous action values directly with semantic intention",
        "mapping -1/+1 to open/close without verified sign semantics",
        "creating a separate gripper reasoning field",
        "using observation_(t+1) as current-time model input",
    ],

    "distinction_from_q":
        "u is the immediate intended action; q is the broader manipulation stage",
}

# ---------------------------------------------------------
# 7. g — expected resulting state
# ---------------------------------------------------------

g = {
    "name": "g",
    "meaning":
        "expected near-term state resulting from successful execution "
        "of u from the current state",

    "question":
        "If the current intended action succeeds, what near-term state "
        "should result?",

    "canonical_values": [
        "end_effector_closer_to_target",
        "end_effector_aligned_with_target",
        "object_secured_by_gripper",
        "object_lifted",
        "object_closer_to_destination",
        "object_aligned_with_destination",
        "object_supported_at_destination",
        "object_released",
        "stable_task_completion_state",
        "uncertain",
    ],

    "allowed_generation_evidence": [
        "task-level language context",
        "current observation_t",
        "expert action_t",
        "same-episode past/current temporal context",
    ],

    "allowed_review_evidence": [
        "observation_(t+1)",
        "reward_t",
        "done_t",
    ],

    "future_state_rule":
        "future evidence may validate whether g was reasonable, but "
        "g must represent an expectation from timestep t rather than "
        "a copied description of observation_(t+1)",

    "prohibited_evidence_use": [
        "copying observation_(t+1) verbatim into g",
        "using future observation as current policy input",
        "equating terminal reward with a timestep-level expected state",
        "assuming task success from the task goal alone",
    ],

    "uncertainty_rule":
        "use uncertain when the immediate intended consequence cannot "
        "be uniquely determined from current evidence and expert action",
}

# ---------------------------------------------------------
# 8. Annotation decision procedure
# ---------------------------------------------------------

decision_procedure = [
    {
        "step": 1,
        "instruction":
            "Confirm the transition belongs to one episode and "
            "satisfies 0 <= t < T-1.",
    },
    {
        "step": 2,
        "instruction":
            "Read the language instruction only as task-level context.",
    },
    {
        "step": 3,
        "instruction":
            "Inspect observation_t and identify visible/manipulation evidence.",
    },
    {
        "step": 4,
        "instruction":
            "Inspect expert action_t as offline expert-action evidence.",
    },
    {
        "step": 5,
        "instruction":
            "Assign q as the broader current manipulation stage.",
    },
    {
        "step": 6,
        "instruction":
            "Assign e as the entity most directly relevant to u.",
    },
    {
        "step": 7,
        "instruction":
            "Assign rho only if the task-relevant relation is supported.",
    },
    {
        "step": 8,
        "instruction":
            "Assign u as the immediate action intention, with gripper "
            "intention nested inside u.",
    },
    {
        "step": 9,
        "instruction":
            "Assign g as the expected near-term consequence of u.",
    },
    {
        "step": 10,
        "instruction":
            "Optionally inspect observation_(t+1), reward, and done only "
            "for offline consistency review.",
    },
    {
        "step": 11,
        "instruction":
            "If any field lacks sufficient evidence, mark that field "
            "uncertain rather than fabricating a value.",
    },
    {
        "step": 12,
        "instruction":
            "Keep the annotation as a candidate until review accepts it.",
    },
]

# ---------------------------------------------------------
# 9. Candidate annotation record
# ---------------------------------------------------------

annotation_record = {
    "transition_id":
        "<task_file>::<demo_N>::t=<integer>",

    "reasoning": {
        "q": "<canonical q value>",
        "e": "<normalized entity or uncertain>",
        "rho": {
            "subject": "<entity/end_effector>",
            "relation": "<canonical rho relation>",
            "reference": "<entity/destination>",
        },
        "u": {
            "arm_intention": "<canonical arm intention>",
            "gripper_intention":
                "<open|close|hold|uncertain>",
        },
        "g": "<canonical expected-state value>",
    },

    "review_metadata": {
        "annotation_status":
            "candidate|needs_review|accepted|rejected",
        "field_confidence":
            {
                "q": "<high|medium|low>",
                "e": "<high|medium|low>",
                "rho": "<high|medium|low>",
                "u": "<high|medium|low>",
                "g": "<high|medium|low>",
            },
        "evidence_notes":
            "free-text explanation grounded in inspected evidence",
    },

    "schema_note":
        "review metadata is not part of the five reasoning fields",
}

# ---------------------------------------------------------
# 10. Cross-field consistency rules
# ---------------------------------------------------------

cross_field_rules = [
    "q and u must be temporally compatible, but they must not be identical by definition.",
    "e must be relevant to the immediate intention u.",
    "rho must describe a relation that is relevant to e, u, or the destination state.",
    "g must be a plausible near-term consequence of u from the current state.",
    "gripper intention must appear only inside u.",
    "an uncertain field does not force all other fields to be uncertain.",
    "future observation may check g but cannot retroactively redefine current-time input.",
    "task completion does not imply every preceding transition has the same q, u, or g.",
]

# ---------------------------------------------------------
# 11. Protocol object
# ---------------------------------------------------------

protocol = {
    "schema_version":
        "day19_block2_five_field_annotation_protocol_v1",

    "scheduled_research_date":
        "2026-10-04",

    "actual_catchup_execution_date":
        "2026-10-10",

    "starting_commit":
        EXPECTED_HEAD,

    "protocol_status":
        "candidate_protocol_not_yet_G1_verified",

    "global_rules":
        global_rules,

    "fields": {
        "q": q,
        "e": e,
        "rho": rho,
        "u": u,
        "g": g,
    },

    "decision_procedure":
        decision_procedure,

    "candidate_annotation_record":
        annotation_record,

    "cross_field_consistency_rules":
        cross_field_rules,

    "annotation_counts": {
        "candidate_real_annotations": 0,
        "accepted_real_annotations": 0,
        "rejected_real_annotations": 0,
    },

    "gate_status_after_block2_definition": {
        "G1_field_semantics": "unverified",
        "G2_ground_truth_annotations": "unverified",
        "G3_leakage_safe_splits": "unverified",
        "G4_native_training_loss": "unverified",
        "G5_parameter_isolation": "unverified",
        "G6_controls_and_metrics": "unverified",
        "G7_compute_and_safety": "unverified",
    },

    "training_ready": False,

    "activity": {
        "model_inferences": 0,
        "training_steps": 0,
        "simulator_actions": 0,
    },
}

# ---------------------------------------------------------
# 12. Internal integrity checks
# ---------------------------------------------------------

req(
    list(protocol["fields"].keys()) == FIELDS,
    "field order/schema changed"
)

req(
    protocol["fields"]["u"]["gripper_intention_rule"]
    .startswith("gripper intention belongs inside u"),
    "gripper rule changed"
)

req(
    "sixth reasoning field"
    in protocol["global_rules"]["gripper_rule"],
    "sixth-field prohibition missing"
)

req(
    "may not be exposed as current-time policy input"
    in protocol["global_rules"]["future_state_rule"],
    "future leakage rule missing"
)

req(
    protocol["annotation_counts"]["candidate_real_annotations"] == 0,
    "candidate labels unexpectedly created"
)

req(
    protocol["annotation_counts"]["accepted_real_annotations"] == 0,
    "accepted labels unexpectedly created"
)

req(
    all(
        v == "unverified"
        for v in protocol[
            "gate_status_after_block2_definition"
        ].values()
    ),
    "gate falsely promoted"
)

req(
    protocol["training_ready"] is False,
    "training falsely ready"
)

# ---------------------------------------------------------
# 13. Write machine-readable protocol
# ---------------------------------------------------------

OUT_JSON.write_text(
    json.dumps(
        protocol,
        indent=2,
        sort_keys=False
    ) + "\n"
)

# ---------------------------------------------------------
# 14. Human-readable protocol note
# ---------------------------------------------------------

note = """# Day 19 Block 2 — Five-Field Semantic Annotation Protocol

**Scheduled research date:** October 4, 2026.

**Actual catch-up execution:** October 10, 2026.

**Starting checkpoint:** `152ef9c`.

## Purpose

This block formalizes the candidate semantic annotation protocol
for the real LIBERO transition representation:

`(q, e, rho, u, g)`

No real transition is annotated or accepted in this block.

## q — Current Subtask / Stage

`q` answers:

> What broader manipulation stage is being executed now?

Canonical stages are:

- approach object
- align for grasp
- grasp object
- lift object
- transport object
- align for place
- place object
- release object
- retreat or stabilize
- uncertain

`q` describes the broader stage and must not simply duplicate `u`.

## e — Relevant Entity

`e` is the physical entity most directly relevant to the current
action intention.

Its identity must be grounded using task context and current
observation.

The task filename alone cannot establish `e`.

The manipulated object is not automatically `e` for every stage;
during goal-directed alignment, for example, the destination may
be the directly relevant entity.

## rho — Spatial / Interaction Relation

`rho` captures the task-relevant relation that helps explain the
current action.

It is represented internally as:

`(subject, relation, reference)`

inside the single field `rho`.

Allowed candidate relations include:

- separated
- near
- aligned for interaction
- contact
- held by gripper
- moving toward
- above/over target
- supported by
- at destination
- uncertain

Axis-specific relations such as left/right/front/behind are not
permitted until the relevant coordinate frame has been independently
verified.

A relation appearing in the task instruction must not be assumed to
remain true at every timestep.

## u — Immediate Action Intention

`u` answers:

> What immediate manipulation action is intended now?

It contains:

- arm intention
- gripper intention

The gripper intention therefore remains **inside `u`**.

There is no sixth reasoning field.

Possible gripper-intention values are:

- open
- close
- hold
- uncertain

However, raw action-channel sign cannot currently determine
open versus close because the `-1/+1` sign convention remains
unverified.

When evidence is insufficient, gripper intention must be marked
`uncertain`.

## g — Expected Resulting State

`g` is the expected near-term consequence if `u` succeeds.

Examples include:

- end effector closer to target
- end effector aligned with target
- object secured by gripper
- object lifted
- object closer to destination
- object aligned with destination
- object supported at destination
- object released
- stable task-completion state
- uncertain

`g` is an expectation formed from timestep `t`.

`observation_(t+1)` may be inspected offline to review whether the
expectation was reasonable, but it must not become current-time
policy input and must not simply be copied into `g`.

## Ambiguity Rule

If the available evidence does not uniquely support a field value,
that field must be marked `uncertain`.

The annotation protocol prefers uncertainty over fabricated
precision.

## Candidate Versus Ground Truth

Any future protocol-compliant annotation begins as a **candidate**.

Candidate status does not establish ground truth.

Acceptance requires the review procedure defined in later work.

## Current Readiness

Real candidate annotations created: **0**.

Real accepted annotations: **0**.

G1–G7 remain **UNVERIFIED**.

Training readiness remains **FALSE**.

No model inference, training, or simulator rollout occurred.
"""

OUT_NOTE.write_text(note)

print("PASS: q operational semantics defined")
print("PASS: e operational semantics defined")
print("PASS: rho operational semantics defined")
print("PASS: u operational semantics defined")
print("PASS: g operational semantics defined")
print("PASS: exact schema remains (q,e,rho,u,g)")
print("PASS: gripper intention remains inside u")
print("PASS: no sixth reasoning field")
print("PASS: gripper -1/+1 sign semantics remain unresolved")
print("PASS: future-state leakage rule preserved")
print("PASS: ambiguity/uncertainty rule defined")
print("PASS: candidate-vs-ground-truth boundary defined")
print("PASS: zero candidate/accepted real annotations")
print("PASS: G1-G7 remain unverified")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print("DAY 19 BLOCK 2 FIVE-FIELD PROTOCOL: PASS")
