"""Day 26 Block 1: verify source-level temporal separation.

Read-only source analysis followed by evidence creation and Git closure.
No model loading, optimizer, or training.
"""

from pathlib import Path
import ast
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "a87a1de"

SCRIPT = "experiments/day26/01_close_temporal_provenance_audit.py"
REPORT = "outputs/day26/01_temporal_provenance_audit.json"
NOTE = "notes/day26_block1_temporal_provenance_audit.md"

NATIVE = "experiments/day23/05_native_loss_adapter_gradient.py"
BOUNDARY = "src/reasoning/inference_source_boundary.py"
GATE = "outputs/day25/04_final_gate_review.json"

POLICY = (
    ROOT.parent /
    "third_party/lerobot/src/lerobot/policies/"
    "smolvla/modeling_smolvla.py"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def run_git(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
    )


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def section(title):
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)


section("DAY 26 BLOCK 1 — TEMPORAL AUDIT AND GIT CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected starting commit"
)
require(
    git("branch", "--show-current") == "main",
    "Unexpected branch"
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Local and origin/main differ"
)

require(
    git("status", "--porcelain", "--untracked-files=all")
    .splitlines() == ["?? " + SCRIPT],
    "Unexpected working-tree changes"
)

print("PASS: Day 25 baseline verified")
print("PASS: previous research unchanged")


section("1. VERIFY CURRENT-TIMESTEP DATA ACCESS")

native_path = ROOT / NATIVE
require(native_path.is_file(), "Native-loss source missing")

native_source = native_path.read_text(encoding="utf-8")
native_tree = ast.parse(native_source)

accesses = {
    ast.unparse(node)
    for node in ast.walk(native_tree)
    if isinstance(node, ast.Subscript)
}

expected_observations = {
    "episode['obs/agentview_rgb'][t]",
    "episode['obs/eye_in_hand_rgb'][t]",
    "episode['obs/ee_states'][t]",
    "episode['obs/gripper_states'][t]",
}

require(
    expected_observations <= accesses,
    "Current-timestep observation indexing mismatch"
)

for expression in sorted(expected_observations):
    print("PASS:", expression)

require(
    "episode['actions'][t:t + 50]" in accesses,
    "Expected expert-action chunk not found"
)

print("PASS: expert action chunk indexed at t:t+50")


section("2. VERIFY TRAINING INPUT/TARGET SEPARATION")

raw_assignments = [
    node for node in ast.walk(native_tree)
    if isinstance(node, ast.Assign)
    and any(
        isinstance(target, ast.Name)
        and target.id == "raw"
        for target in node.targets
    )
    and isinstance(node.value, ast.Dict)
]

require(
    len(raw_assignments) == 1,
    "Expected one native-loss raw-batch construction"
)

raw = raw_assignments[0].value

require(
    all(isinstance(key, ast.Constant) for key in raw.keys),
    "Unexpected dynamic raw-batch keys"
)

batch_keys = {
    key.value for key in raw.keys
}

expected_keys = {
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
    "task",
    "action",
}

require(
    batch_keys == expected_keys,
    "Unexpected training batch fields"
)

require(
    any(
        ast.unparse(value) ==
        "torch.from_numpy(actions).unsqueeze(0)"
        for key, value in zip(raw.keys, raw.values)
        if key.value == "action"
    ),
    "Expert action target assignment mismatch"
)

require(
    any(
        ast.unparse(value) == "[ann['language_instruction']]"
        for key, value in zip(raw.keys, raw.values)
        if key.value == "task"
    ),
    "Offline task-instruction assignment mismatch"
)

print("PASS: observation, state, task, and action identified")
print("PASS: expert actions assigned to action target")
print("PASS: task instruction originates from offline annotation")
print("NOTE: source indexing is not live provenance verification")


section("3. VERIFY INSTALLED SMOLVLA INFERENCE METHODS")

require(POLICY.is_file(), "Installed SmolVLA source missing")

policy_source = POLICY.read_text(encoding="utf-8")
policy_tree = ast.parse(policy_source)

classes = [
    node for node in policy_tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "SmolVLAPolicy"
]

require(len(classes) == 1, "SmolVLAPolicy missing")

methods = {
    node.name: node
    for node in classes[0].body
    if isinstance(node, ast.FunctionDef)
}

for name in (
    "predict_action_chunk",
    "select_action",
    "forward",
):
    require(name in methods, f"Missing inference method: {name}")
    print("PASS:", name)

for name in ("predict_action_chunk", "select_action"):
    code = ast.get_source_segment(
        policy_source, methods[name]
    )

    require(code is not None, "Method source unavailable")

    require(
        "populate_queues" in code
        and "exclude_keys=[ACTION]" in code,
        f"Expected action exclusion not found in {name}"
    )

print("PASS: action key excluded from observed queue population")
print("NOTE: static analysis does not prove live inference safety")


section("4. VERIFY PREVIOUS SAFETY BOUNDARIES")

boundary_path = ROOT / BOUNDARY
require(boundary_path.is_file(), "Inference boundary missing")

boundary_source = boundary_path.read_text(encoding="utf-8")

for token in (
    "temporal_provenance_verified=False",
    "reasoning_source_verified=False",
    "adapter_conditioning_authorized=False",
):
    require(
        token in boundary_source,
        "Missing boundary restriction: " + token
    )

previous = json.loads((ROOT / GATE).read_text())

require(
    previous["gates"]["G5"] == "UNVERIFIED",
    "Previous G5 decision changed"
)

require(
    previous["training_readiness"] is False,
    "Training prematurely authorized"
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected historical optimizer steps"
)

print("PASS: source boundary remains deny-by-default")
print("PASS: live temporal provenance remains UNVERIFIED")
print("PASS: adapter conditioning remains unauthorized")


section("5. WRITE REPRODUCIBLE AUDIT EVIDENCE")

report_path = ROOT / REPORT
note_path = ROOT / NOTE

require(
    not report_path.exists() and not note_path.exists(),
    "Block 1 output already exists"
)

report = {
    "research_day": 26,
    "block": 1,
    "baseline_commit": BASELINE,
    "status": "SOURCE_LEVEL_TEMPORAL_AUDIT_PASSED",
    "current_observation_t_index_verified": True,
    "current_observation_fields": sorted(expected_observations),
    "expert_action_target_slice": "t:t+50",
    "training_batch_keys": sorted(batch_keys),
    "expert_actions_separate_training_target": True,
    "inference_action_queue_exclusion_source_verified": True,
    "offline_instruction_source_identified": True,
    "live_sensor_origin_authenticated": False,
    "live_instruction_origin_authenticated": False,
    "inference_timestep_synchronization_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "adapter_conditioning_authorized": False,
    "full_model_loaded": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
    "source_sha256": {
        NATIVE: sha256(native_path),
        BOUNDARY: sha256(boundary_path),
        GATE: sha256(ROOT / GATE),
        "installed_lerobot/smolvla/modeling_smolvla.py":
            sha256(POLICY),
    },
}

report_path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

note = """# Day 26 Block 1 — Temporal Provenance Audit

Starting Git commit: `a87a1de`.

## Verified Findings

- LIBERO camera observations are indexed at current timestep `t`.
- End-effector and gripper states are indexed at `t`.
- Expert actions are extracted from `t:t+50`.
- Expert actions are assigned to the supervised `action` target.
- SmolVLA inference methods and action queue exclusions were
  identified in the installed source.
- Previous deny-by-default reasoning safeguards remain present.

## Critical Scientific Distinction

Source-level indexing does not authenticate a live sensor stream,
verify synchronization, or establish inference-time provenance.

The offline language instruction is read from the accepted
annotation record in the inspected experiment. Its existence
does not demonstrate live instruction provenance.

Expert action chunks are permissible supervised training targets,
but cannot be used as inference-time reasoning inputs.

No validated non-oracle reasoning generator was established.

## Day 26 Block 2 Requirements

Implement a provenance protocol that:
- Associates current inputs with an explicit timestep.
- Rejects mismatched or future-timestep inputs.
- Separates externally supplied metadata from authenticated origin.
- Does not use gold reasoning or expert future actions.
- Does not authorize adapter conditioning without verified reasoning.

## Gate Status

- G5: **UNVERIFIED**
- G6: **UNVERIFIED**
- G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

Daily research reporting remains required at day closure.
"""

note_path.write_text(
    note.rstrip("\n") + "\n",
    encoding="utf-8",
)

print("PASS: evidence JSON created")
print("PASS: research note created")


section("6. COMMIT AND PUSH BLOCK 1")

artifacts = {SCRIPT, REPORT, NOTE}

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all"
        ).splitlines()
    ) == {"?? " + path for path in artifacts},
    "Unexpected research artifact set"
)

run_git("add", "--", *sorted(artifacts))

require(
    set(
        git("diff", "--cached", "--name-only").splitlines()
    ) == artifacts,
    "Staged-file allowlist mismatch"
)

run_git("diff", "--cached", "--check")

run_git(
    "commit",
    "-m",
    "Day 26 Block 1: verify source-level temporal separation"
)

commit = git("rev-parse", "--short", "HEAD")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Push synchronization failed"
)

require(
    not git("status", "--porcelain"),
    "Working tree not clean"
)

print("PASS: Block 1 committed and pushed")
print("Commit:", commit)
print("PASS: local HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 26 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("G5: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 26 BLOCK 1 CLOSURE COMPLETE")
