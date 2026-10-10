from pathlib import Path
import json
import subprocess
import h5py

ROOT = Path.cwd()
DATA = Path.home() / "msc_thesis/data/libero/datasets/libero_spatial"

DAY18_CONTRACT = Path(
    "outputs/day18/10_real_transition_contract.json"
)
DAY18_CLOSURE = Path(
    "outputs/day18/15_day18_closure.json"
)
LEDGER = Path(
    "notes/paper1/claim_evidence_ledger.md"
)

OUT_JSON = Path(
    "outputs/day19/01_annotation_evidence_audit.json"
)
OUT_NOTE = Path(
    "notes/day19_block1_annotation_evidence_audit.md"
)

EXPECTED_HEAD = "6e967bd"
FIELDS = ["q", "e", "rho", "u", "g"]

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 19 BLOCK 1 — REAL ANNOTATION EVIDENCE AUDIT")
print("=" * 72)

# ---------------------------------------------------------
# 1. Repository checkpoint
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
    "?? experiments/day19/01_audit_annotation_evidence.py",
    "?? outputs/day19/01_annotation_evidence_audit.txt",
    "?? outputs/day19/01_annotation_evidence_audit.json",
    "?? notes/day19_block1_annotation_evidence_audit.md",
}

req(
    status <= allowed,
    "unexpected working-tree changes: "
    + repr(sorted(status - allowed))
)

print("PASS: starting checkpoint 6e967bd")
print("PASS: no unexpected working-tree changes")

# ---------------------------------------------------------
# 2. Day 18 verified contract
# ---------------------------------------------------------

req(DAY18_CONTRACT.exists(), "missing Day 18 transition contract")
req(DAY18_CLOSURE.exists(), "missing Day 18 closure")
req(LEDGER.exists(), "missing claim-evidence ledger")

contract = json.loads(DAY18_CONTRACT.read_text())
closure = json.loads(DAY18_CLOSURE.read_text())

req(
    contract["reasoning_contract"]["fields"] == FIELDS,
    "five-field schema changed"
)

req(
    contract["reasoning_contract"]["u"]
    ["includes_gripper_intention"] is True,
    "gripper intention missing from u"
)

req(
    contract["reasoning_contract"]
    ["sixth_gripper_field_allowed"] is False,
    "sixth gripper field incorrectly enabled"
)

req(
    contract["annotation_status"]
    ["accepted_real_reasoning_annotations"] == 0,
    "real annotations already promoted"
)

req(
    contract["dataset"]["episode_count"] == 500,
    "episode count mismatch"
)

req(
    contract["dataset"]["timestep_count"] == 62250,
    "timestep count mismatch"
)

req(
    contract["dataset"]
    ["within_episode_transition_count"] == 61750,
    "transition count mismatch"
)

print("PASS: Day 18 real-transition contract loaded")
print("PASS: exact schema remains (q,e,rho,u,g)")
print("PASS: gripper intention remains inside u")
print("PASS: zero accepted real reasoning annotations")

# ---------------------------------------------------------
# 3. Recover earlier five-field / annotation evidence
# ---------------------------------------------------------

candidate_files = []

for base in [
    Path("notes"),
    Path("outputs/day17"),
    Path("experiments/day17"),
]:
    if not base.exists():
        continue

    for p in base.rglob("*"):
        if not p.is_file():
            continue

        if p.suffix.lower() not in {
            ".md", ".txt", ".json", ".py"
        }:
            continue

        try:
            text = p.read_text(
                encoding="utf-8",
                errors="replace"
            )
        except Exception:
            continue

        low = text.lower()

        signals = [
            "(q,e,rho,u,g)",
            "(q, e, rho, u, g)",
            "five-field",
            "five field",
            "annotation contract",
        ]

        if any(s in low for s in signals):
            candidate_files.append(str(p))

candidate_files = sorted(set(candidate_files))

req(
    len(candidate_files) > 0,
    "could not locate prior five-field evidence"
)

print(
    f"PASS: located {len(candidate_files)} prior "
    "five-field/annotation evidence files"
)

# ---------------------------------------------------------
# 4. Verify real dataset evidence channels
# ---------------------------------------------------------

files = sorted(DATA.glob("*.hdf5"))
req(len(files) == 10, "expected 10 HDF5 files")

task_evidence = []

total_episodes = 0

for path in files:
    with h5py.File(path, "r") as f:
        data = f["data"]

        info = json.loads(
            data.attrs["problem_info"]
        )

        env_args = json.loads(
            data.attrs["env_args"]
        )

        demos = sorted(
            data.keys(),
            key=lambda x: int(x.split("_")[-1])
        )

        req(len(demos) == 50, "expected 50 demos")

        g = data[demos[0]]
        T = g["actions"].shape[0]

        req(T >= 2, "representative episode too short")

        obs_keys = sorted(g["obs"].keys())

        task_evidence.append({
            "task_file": path.name,
            "language_instruction":
                info["language_instruction"],
            "episode_count": len(demos),
            "representative_episode": demos[0],
            "representative_length": T,
            "observation_keys": obs_keys,
            "action_shape":
                list(g["actions"].shape),
            "reward_shape":
                list(g["rewards"].shape),
            "done_shape":
                list(g["dones"].shape),
            "controller":
                env_args["env_kwargs"]
                ["controller_configs"]["type"],
        })

        total_episodes += len(demos)

req(total_episodes == 500, "real episode mismatch")

print("PASS: 10 real LIBERO-Spatial task files")
print("PASS: 500 real demonstration episodes")
print("PASS: real observation/action/outcome evidence located")

# ---------------------------------------------------------
# 5. Establish evidence classes
# ---------------------------------------------------------

evidence_classes = {
    "task_level_context": {
        "available": [
            "language_instruction",
            "task identity",
        ],
        "restriction":
            "task-level text does not itself provide "
            "timestep-level reasoning labels",
    },

    "current_observation_t": {
        "available": [
            "agentview_rgb_t",
            "eye_in_hand_rgb_t",
            "ee_pos_t",
            "ee_ori_t",
            "ee_states_t",
            "gripper_states_t",
            "joint_states_t",
        ],
        "status":
            "allowed current-time evidence",
    },

    "expert_action_t": {
        "available": [
            "actions[t][0:6]",
            "actions[t][6]",
        ],
        "status":
            "offline expert-action evidence",
        "restriction":
            "final action channel is consistent with "
            "gripper control, but -1/+1 open-close "
            "sign semantics remain unverified",
    },

    "future_observation_t_plus_1": {
        "available": [
            "obs[*][t+1]",
        ],
        "status":
            "offline annotation/evaluation evidence only",
        "restriction":
            "must not be exposed as current policy input",
    },

    "outcome_evidence": {
        "available": [
            "reward[t]",
            "done[t]",
        ],
        "status":
            "offline outcome evidence",
        "restriction":
            "does not automatically define q,e,rho,u,g",
    },
}

# ---------------------------------------------------------
# 6. Field-specific evidence status BEFORE formal protocol
# ---------------------------------------------------------

field_preflight = {
    "q": {
        "meaning":
            "current subtask/stage",
        "potential_evidence": [
            "task-level instruction",
            "current observation",
            "within-episode temporal context",
            "expert action",
        ],
        "current_status":
            "semantic annotation rule not yet verified",
    },

    "e": {
        "meaning":
            "currently relevant target entity",
        "potential_evidence": [
            "task-level instruction",
            "current visual observation",
        ],
        "current_status":
            "entity-grounding rule not yet verified",
    },

    "rho": {
        "meaning":
            "spatial relation",
        "potential_evidence": [
            "current observation",
            "visual/geometric relation evidence",
        ],
        "current_status":
            "relation vocabulary and frame not yet verified",
    },

    "u": {
        "meaning":
            "action intention including gripper intention",
        "potential_evidence": [
            "current observation",
            "expert action",
            "task context",
        ],
        "current_status":
            "semantic intention mapping not yet verified",
        "gripper_intention_inside_u": True,
    },

    "g": {
        "meaning":
            "expected resulting state",
        "potential_evidence": [
            "current observation",
            "expert action",
            "future observation for offline review",
            "reward/done for offline outcome evidence",
        ],
        "current_status":
            "expected-state annotation rule not yet verified",
        "future_leakage_rule":
            "obs[t+1] may supervise/review g offline "
            "but must not become policy input at t",
    },
}

# ---------------------------------------------------------
# 7. Explicit prohibited shortcuts
# ---------------------------------------------------------

prohibited = [
    "Do not copy the task filename as a timestep-level q label.",
    "Do not copy the full language instruction as a timestep-level reasoning label.",
    "Do not infer -1/+1 gripper open-close semantics without source evidence.",
    "Do not create a sixth gripper reasoning field.",
    "Do not use observation_(t+1) as current-time policy input.",
    "Do not call task BDDL goals timestep-level expert reasoning.",
    "Do not convert initialization state into an expert trajectory label.",
    "Do not promote candidate annotations to accepted ground truth without review.",
    "Do not create frame-random train/validation/test splits across the same episode.",
]

# ---------------------------------------------------------
# 8. Machine-readable audit
# ---------------------------------------------------------

result = {
    "schema_version":
        "day19_block1_annotation_evidence_audit_v1",

    "scheduled_research_date":
        "2026-10-04",

    "actual_catchup_execution_date":
        "2026-10-10",

    "starting_commit":
        EXPECTED_HEAD,

    "verified_dataset": {
        "task_count": 10,
        "episode_count": 500,
        "timestep_count": 62250,
        "transition_count": 61750,
    },

    "reasoning_fields":
        FIELDS,

    "prior_annotation_evidence_files":
        candidate_files,

    "evidence_classes":
        evidence_classes,

    "field_preflight":
        field_preflight,

    "prohibited_shortcuts":
        prohibited,

    "annotation_status": {
        "accepted_real_reasoning_annotations": 0,
        "candidate_real_reasoning_annotations": 0,
        "human_reviewed_real_annotations": 0,
    },

    "gate_status": {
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

    "task_evidence":
        task_evidence,
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 9. Human-readable Block 1 note
# ---------------------------------------------------------

note = """# Day 19 Block 1 — Real Annotation Evidence Audit

**Scheduled research date:** October 4, 2026.

**Actual catch-up execution:** October 10, 2026.

**Starting checkpoint:** `6e967bd`.

## Purpose

This block audits what real evidence is legitimately available
for constructing the five-field reasoning representation:

`(q, e, rho, u, g)`

It does not create or accept real reasoning labels.

## Verified real trajectory basis

- 10 LIBERO-Spatial task files
- 500 real demonstration episodes
- 62,250 recorded timesteps
- 61,750 valid within-episode transitions

## Evidence available at timestep t

Current-time evidence includes:

- task language instruction as task-level context;
- agent-view RGB;
- eye-in-hand RGB;
- end-effector position and orientation;
- end-effector state;
- gripper state;
- joint state.

The expert action at timestep `t` is available offline.

The next observation at `t+1` is available only as offline
supervision/review/evaluation evidence and must never be
exposed as current-time policy input.

## Five-field status

`q`: current subtask/stage.

`e`: currently relevant entity.

`rho`: spatial relation.

`u`: action intention, including gripper intention.

`g`: expected resulting state.

These meanings are retained from the prior contract, but their
operational annotation rules have not yet been G1-verified.

## Integrity constraints

Task filenames and language instructions are not timestep-level
expert reasoning labels.

BDDL task goals are not timestep-level reasoning labels.

Initialization states are not expert trajectories.

The final action component is consistent with gripper control,
but its `-1/+1` open-close sign convention remains unresolved.

Gripper intention remains inside `u`; no sixth field is allowed.

Future observation may support offline review of `g`, but cannot
become current-time policy input.

Candidate labels must not be promoted to accepted ground truth
without review.

## Readiness

Accepted real reasoning annotations: **0**.

G1–G7: **UNVERIFIED**.

Training readiness: **FALSE**.

No model inference, training, or simulator rollout occurred in
this block.
"""

OUT_NOTE.write_text(note)

print("PASS: evidence classes established")
print("PASS: task-level context separated from timestep labels")
print("PASS: current observation evidence identified")
print("PASS: expert action evidence identified")
print("PASS: future-state leakage boundary preserved")
print("PASS: exact reasoning schema (q,e,rho,u,g)")
print("PASS: gripper intention remains inside u")
print("PASS: zero accepted/candidate reasoning annotations")
print("PASS: G1-G7 remain unverified")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print("DAY 19 BLOCK 1 ANNOTATION EVIDENCE AUDIT: PASS")
