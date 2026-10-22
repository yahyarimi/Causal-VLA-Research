"""Day 38 — final evidence review, research note, commit and push.

Uses existing structured evidence only.
No HDF5 access, simulator, inference, action execution,
adapter activation, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "14d57b7"

SCRIPT = "experiments/day38/04b_close_day38.py"
AUDIT_SCRIPT = "experiments/day38/04_integrate_research_evidence.py"

AUDIT_JSON = "outputs/day38/04_integrated_research_evidence.json"
CLOSURE_JSON = "outputs/day38/04b_day38_closure.json"
NOTE = "notes/day38_final_research_closure.md"

ARTIFACTS = {
    SCRIPT,
    AUDIT_SCRIPT,
    AUDIT_JSON,
    CLOSURE_JSON,
    NOTE,
}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def git_run(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
    )


def status():
    return set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    )


def load(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing: " + relative)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def digest(relative):
    return sha256(
        (ROOT / relative).read_bytes()
    ).hexdigest()


def save_new(relative, content):
    path = ROOT / relative

    require(
        not path.exists(),
        "Refusing to overwrite: " + relative,
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as f:
        f.write(content.rstrip("\n") + "\n")


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 38 — FINAL RESEARCH CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "GitHub synchronization mismatch",
)

require(
    status() == {
        "?? " + SCRIPT,
        "?? " + AUDIT_SCRIPT,
        "?? " + AUDIT_JSON,
    },
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)

require(
    not (ROOT / CLOSURE_JSON).exists()
    and not (ROOT / NOTE).exists(),
    "Closure artifacts already exist",
)

for relative in (SCRIPT, AUDIT_SCRIPT):
    ast.parse(
        (ROOT / relative).read_text(encoding="utf-8"),
        filename=relative,
    )

print("PASS: Block 3 closing commit verified")
print("PASS: HEAD matches origin/main")
print("PASS: exact Block 4 artifact scope")
print("PASS: both research scripts parse")


section("1. VERIFY INTEGRATED RESEARCH EVIDENCE")

audit = load(AUDIT_JSON)

require(
    audit["status"]
    == "INTEGRATED_EVIDENCE_AND_DECISION_AUDIT_COMPLETED",
    "Block 4A did not complete",
)

require(
    audit["baseline_commit"] == BASELINE,
    "Unexpected Block 4A baseline",
)

require(
    audit["blocks_closed"] == [1, 2, 3],
    "Previous research blocks not closed",
)

expected_verified = {
    "recorded_action_contract",
    "offline_controller_scaling",
    "offline_gripper_sign_semantics",
    "saved_action_boundary_violations",
    "local_camera_mapping",
    "local_state_composition",
    "synthetic_image_preprocessing_parity",
    "recorded_reconstruction_asset_descriptors",
    "bddl_reference_discrepancy_documented",
}

require(
    expected_verified.issubset(audit["verified"]),
    "Missing verified evidence",
)

for key in expected_verified:
    require(
        audit["verified"][key] is True,
        "Unverified result: " + key,
    )

require(
    audit["action_boundary_violations"]
    == [0, 0, 0, 0, 0, 0, 22],
    "Action boundary results changed",
)

require(
    audit["first_selected_gripper_command"] < -1.0,
    "First selected action boundary issue missing",
)

print("PASS: Blocks 1, 2 and 3 integrated")
print("PASS: recorded action contract verified")
print("PASS: offline controller behavior verified")
print("PASS: local observation parity verified")
print("PASS: BDDL discrepancy documented")


section("2. VERIFY SCIENTIFIC RESTRICTIONS")

decision = audit["decision"]

require(
    decision["continue_offline_reproducibility_work"]
    is True,
    "Unexpected next-stage decision",
)

restricted = (
    "integrated_runtime_compatibility_verified",
    "exact_environment_reconstruction_verified",
    "controller_calibration_verified",
    "runtime_action_adapter_authorized",
    "live_rollout_authorized",
    "libero_task_success_evaluated",
    "adapter_conditioning_authorized",
    "training_readiness",
)

for key in restricted:
    require(
        decision[key] is False,
        "Scientific restriction violated: " + key,
    )

for key in (
    "expert_action_values_read",
    "observation_values_read",
    "initial_state_values_read",
    "model_xml_content_read",
    "model_weights_loaded",
    "policy_inference_executed",
    "simulator_imported",
    "simulator_actions_executed",
    "optimizer_created",
    "training_performed",
    "adapter_conditioning_authorized",
    "training_readiness",
):
    require(
        audit[key] is False,
        "Unexpected execution or authorization: " + key,
    )

require(
    audit["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        audit["gates"][gate] == "UNVERIFIED",
        "Scientific gate improperly promoted",
    )

print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: rollout NOT AUTHORIZED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("3. VERIFY DAY 39 RESEARCH PRIORITIES")

priorities = audit["next_stage_prerequisites"]

require(
    len(priorities) == 6,
    "Unexpected prerequisite count",
)

require(
    [p["priority"] for p in priorities]
    == [1, 2, 3, 4, 5, 6],
    "Priorities not ordered",
)

require(
    priorities[0]["topic"]
    == "BDDL and initialization provenance",
    "Unexpected highest research priority",
)

require(
    all(
        p["rollout_authorized"] is False
        for p in priorities
    ),
    "A research priority improperly authorized rollout",
)

for item in priorities:
    print(
        f"P{item['priority']}: {item['topic']}"
    )
    print(" Status:", item["current_status"])

print("PASS: evidence-backed Day 39 priorities verified")


section("4. SAVE FINAL DAY 38 CLOSURE EVIDENCE")

closure = {
    "research_day": 38,
    "status": "DAY38_ALL_FOUR_BLOCKS_CLOSED",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "blocks_closed": [1, 2, 3, 4],
    "integrated_evidence_sha256": digest(AUDIT_JSON),
    "block_closing_commits": {
        "block1": "e506194",
        "block2": "31f7b7d",
        "block3": "14d57b7",
    },
    "scientific_findings": audit["verified"],
    "next_stage_prerequisites": priorities,
    "day39_first_priority":
        "BDDL and initialization provenance",
    "decision": decision,
    "rollout_authorized": False,
    "action_adapter_authorized": False,
    "adapter_conditioning_authorized": False,
    "training_readiness": False,
    "optimizer_steps": 0,
    "simulator_actions_executed": False,
    "libero_task_success_evaluated": False,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

save_new(
    CLOSURE_JSON,
    json.dumps(closure, indent=2),
)

print("PASS: final structured closure evidence saved")


section("5. WRITE FINAL SCIENTIFIC RESEARCH NOTE")

note = """# Day 38 — Final Research Closure

## Research Context

M.Sc. thesis:
**Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation**

Day 38 investigated the interface between the real
SmolVLA checkpoint, the recorded LIBERO observation,
and the Panda robot's control contract.

All four blocks conclude with offline evidence.
No successful robot behavior is claimed.

## Block 1 — Recorded Action Contract

The original LIBERO demonstration provided the
recorded Panda robot and OSC_POSE controller settings.

The episode is `demo_0`, timestep 19.
The HDF5 expert-action dataset has shape [98,7].

No expert action values were used during Day 38.

## Block 2 — Controller and Gripper Semantics

The recorded controller uses delta control.

Source-based offline tests established:

- Normalized arm input limits: [-1,1]
- Translation scaling: 0.05
- Orientation scaling: 0.5
- Panda gripper: sign-dependent cumulative state
- Installed gripper increment parameter: 0.01
- Recorded control frequency: 20 Hz
- Installed simulation timestep: 0.002 seconds
- Nominal internal control steps: 25

The saved SmolVLA prediction shape is [1,50,7].

Across the 50 predicted actions, the first six channels
have no documented input-bound violations, while the
gripper channel contains 22.

The first selected gripper prediction is
-1.0089353322982788, below the documented lower bound.

A hypothetical clipping analysis preserved all gripper
command signs, but clipping was not deployed.

Controller compatibility, actuator response and action
calibration remain unverified.

## Block 3 — Reproducibility Prerequisites

The original demonstration has two 128x128 RGB cameras.

The LOCAL inference bridge maps:

- agentview_rgb -> observation.images.image
- eye_in_hand_rgb -> observation.images.image2
- concat(ee_states, gripper_states) -> observation.state

Synthetic parity tests verified local construction:

- HWC uint8 -> CHW float32
- Divide RGB values by 255
- Bilinear resizing from 128x128 to 256x256
- 180-degree spatial flip
- Eight-dimensional state construction

SmolVLA also uses its configured internal
resize-with-padding target of 512x512.

These results verify local processing, not the
original training-data preprocessing provenance.

### BDDL discrepancy

The HDF5 references an available BDDL filename using
`pick_up_the_black_bowl...`.

The environment metadata references an unavailable
alternate filename using `pick_the_akita_black_bowl...`.

The available BDDL language and objects identify the
Akita black bowl, but equivalence to the missing
alternate definition has not been established.

### Reconstruction metadata

The original episode includes descriptors for:

- init_state: 92 float64 entries
- model_file: scalar object attribute
- num_samples: scalar int64 attribute

Only attribute descriptors were inspected.
Initialization values and model XML contents
were not read in Day 38.

Two distinct Conda environments contain the model
and simulator dependencies. Integrated execution
compatibility remains unverified.

## Block 4 — Integrated Decision

The cumulative evidence does NOT authorize a LIBERO
rollout, model-to-controller runtime adapter, or
adapter training.

G5, G6 and G7 remain UNVERIFIED.

Non-oracle reasoning generation and global enforcement
are unverified.

Adapter conditioning remains DENIED.

Training readiness remains FALSE.

Optimizer steps remain ZERO.

## Day 39 — Prioritized Research Plan

1. BDDL and initialization provenance:
   inspect and assess the original recorded artifacts,
   preserving traceability and avoiding unsupported
   substitution of task definitions.

2. Environment dependency compatibility:
   identify a reproducible environment configuration
   without modifying the verified model environment.

3. Camera and robot-state runtime continuity:
   establish requirements for a later live observation
   interface, without executing a rollout yet.

4. Model-to-controller action calibration:
   investigate gripper bounds and full action semantics
   before authorizing an adapter.

5. Checkpoint provenance and language inputs:
   investigate tokenizer and original task-instruction
   assumptions without using oracle information.

6. Causal reasoning-action gates:
   establish non-oracle reasoning and enforcement
   before considering adapter training.

## Final Decision

Day 38 is complete as an offline contract and
reproducibility investigation.

The next stage is further evidence gathering.
Actual simulator compatibility, task success and
training readiness are not established.
"""

save_new(NOTE, note)

print("PASS: final Day 38 scientific note saved")


section("6. VERIFY AND STAGE FOUR ARTIFACTS")

require(
    len(ARTIFACTS) == 5,
    "Unexpected artifact count",
)

require(
    status() == {"?? " + p for p in ARTIFACTS},
    "Unexpected research files before staging",
)

for filename in sorted(ARTIFACTS):
    path = ROOT / filename

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Invalid artifact: " + filename,
    )

    print("PASS:", filename)

git_run("add", "--", *sorted(ARTIFACTS))

require(
    set(
        git(
            "diff",
            "--cached",
            "--name-only",
        ).splitlines()
    ) == ARTIFACTS,
    "Unexpected staged-file scope",
)

git_run("diff", "--cached", "--check")

print("PASS: exactly five closure artifacts staged")
print("PASS: Git whitespace validation")


section("7. COMMIT DAY 38 CLOSURE")

git_run(
    "commit",
    "-m",
    "Day 38 Block 4: consolidate evidence and close research day",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Day 38 closing commit:", commit)


section("8. PUSH TO PRIVATE GITHUB")

git_run("push", "origin", "main")

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "GitHub synchronization failed",
)

require(
    not status(),
    "Working tree not clean",
)

print("PASS: origin/main synchronized")
print("PASS: working tree clean")


section("DAY 38 — OFFICIAL FINAL STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: CLOSED")
print("Closing commit:", commit)
print("Day 39 starting priority: BDDL and initialization provenance")
print("Integrated runtime compatibility: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Task success: NOT EVALUATED")
print("Action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 38 RESEARCH CLOSURE COMPLETE")
