"""Day 38 Block 1 — final action-contract research audit.

Validate prior source and recorded metadata evidence;
preserve failed diagnostics and successful corrections;
create a research note; commit and push exact artifacts.

No model inference, simulation, expert action retrieval,
adapter conditioning, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "f43f61c"

SCRIPT = "experiments/day38/01g_close_action_contract.py"
OUTPUT = "outputs/day38/01g_action_contract_closure.json"
NOTE = "notes/day38_block1_action_contract.md"

EXPERIMENTS = {
    "experiments/day38/01_audit_action_contract.py",
    "experiments/day38/01b_trace_action_execution.py",
    "experiments/day38/01c_verify_recorded_controller.py",
    "experiments/day38/01d_resolve_recorded_hdf5.py",
    "experiments/day38/01e_verify_controller_contract.py",
    "experiments/day38/01f_verify_controller_contract_corrected.py",
    SCRIPT,
}

EVIDENCE = {
    "initial": "outputs/day38/01_action_contract_audit.json",
    "trace": "outputs/day38/01b_action_execution_trace.json",
    "recovery": "outputs/day38/01d_recorded_hdf5_resolution.json",
    "controller":
        "outputs/day38/01f_controller_contract_verification.json",
}

ARTIFACTS = EXPERIMENTS | set(EVIDENCE.values()) | {
    OUTPUT, NOTE
}


def require(condition, message):
    if not condition:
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
        subprocess.check_output(
            [
                "git", "status", "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def read_json(relative):
    path = ROOT / relative
    require(path.is_file(), f"Missing evidence: {relative}")
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(relative):
    return sha256((ROOT / relative).read_bytes()).hexdigest()


def save_new(relative, content):
    path = ROOT / relative
    require(not path.exists(), f"Refusing overwrite: {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(content.rstrip("\n") + "\n")


def section(name):
    print("\n" + "=" * 68)
    print(name)
    print("=" * 68)


section("DAY 38 BLOCK 1 — FINAL ACTION CONTRACT REVIEW")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Git baseline",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "GitHub synchronization mismatch",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

require(
    status() == {
        "?? " + name
        for name in ARTIFACTS - {NOTE, OUTPUT}
    },
    "Unexpected repository changes: " + repr(sorted(status())),
)

for relative in EXPERIMENTS:
    path = ROOT / relative
    require(path.is_file(), f"Missing script: {relative}")
    ast.parse(path.read_text(encoding="utf-8"))

print("PASS: Day 37 closing commit verified")
print("PASS: GitHub baseline synchronized")
print("PASS: exact experiment scope verified")
print("PASS: all seven experiment scripts parse")
print("PASS: original failed diagnostics preserved")


section("1. VALIDATE DAY 38 SOURCE-AUDIT EVIDENCE")

initial = read_json(EVIDENCE["initial"])
trace = read_json(EVIDENCE["trace"])
recovery = read_json(EVIDENCE["recovery"])
controller = read_json(EVIDENCE["controller"])

expected_statuses = {
    "initial": "ACTION_CONTRACT_SOURCE_AUDIT_COMPLETED",
    "trace": "ACTION_EXECUTION_SOURCE_TRACE_COMPLETED",
    "recovery": "RECORDED_HDF5_PATH_DIAGNOSTIC_COMPLETED",
    "controller": "RECORDED_CONTROLLER_CONTRACT_VERIFIED",
}

records = {
    "initial": initial,
    "trace": trace,
    "recovery": recovery,
    "controller": controller,
}

for label, record in records.items():
    require(
        record["status"] == expected_statuses[label],
        f"Incomplete evidence: {label}",
    )
    require(
        record["baseline_commit"] == BASELINE,
        f"Unexpected baseline: {label}",
    )
    require(
        record["optimizer_steps"] == 0,
        f"Unexpected optimizer steps: {label}",
    )
    require(
        record["adapter_conditioning_authorized"] is False,
        f"Adapter condition changed: {label}",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            f"Scientific gate promoted: {label}/{gate}",
        )

    print("PASS:", label)

require(
    initial["policy_prediction_shape"] == [1, 50, 7],
    "Unexpected policy action shape",
)

require(
    trace["checkpoint_action_contract"] == {
        "chunk_size": 50,
        "n_action_steps": 1,
        "action_dimension": 7,
    },
    "Unexpected action chunk configuration",
)

print("PASS: checkpoint action interface verified")
print("PASS: restrictions preserved across experiments")


section("2. VERIFY ACTION-QUEUE SOURCE CONTRACT")

policy_info = trace["policy_method_inspections"]["policy"]

require(
    policy_info["available"] is True,
    "SmolVLA policy implementation unavailable",
)

methods = {
    item["name"]: item["source"]
    for item in policy_info["methods"]
}

for name in (
    "reset",
    "_get_action_chunk",
    "predict_action_chunk",
    "select_action",
):
    require(
        name in methods,
        "Missing source method: " + name,
    )

select_source = methods["select_action"]

require(
    "self.config.n_action_steps" in select_source,
    "Action queue length not connected to config",
)

require(
    "actions.transpose(0, 1)" in select_source,
    "Expected action chunk queue operation missing",
)

require(
    ".popleft()" in select_source,
    "Expected one-action dequeue missing",
)

require(
    "self.config.n_action_steps" in methods["reset"],
    "Reset queue length not linked to configuration",
)

print("PASS: full action chunk inference method located")
print("PASS: config-limited action queue located")
print("PASS: single action dequeue located")
print("PASS: checkpoint n_action_steps = 1")

print(
    "INTERPRETATION: configured online selection takes "
    "one prediction from each newly generated chunk."
)

print(
    "NOTE: this is source-level policy behavior, "
    "not a successfully executed rollout."
)


section("3. VERIFY RECORDED HDF5 DATASET IDENTITY")

require(
    recovery["resolution"] ==
    "ONE_EXACT_FILENAME_MATCH_FOUND",
    "Ambiguous demonstration file",
)

require(
    len(recovery["exact_matches"]) == 1,
    "Expected one exact HDF5 match",
)

require(
    recovery["episode"] == "demo_0",
    "Unexpected recorded episode",
)

require(
    recovery["timestep"] == 19,
    "Unexpected recorded timestep",
)

require(
    recovery["recorded_episode_metadata_accessible"]
    is True,
    "Recorded episode metadata not accessible",
)

require(
    recovery["expert_action_values_read"] is False,
    "Recovery should not read expert action values",
)

require(
    controller["recorded_controller_metadata_verified"]
    is True,
    "Recorded controller not verified",
)

require(
    controller["original_hdf5_path"] ==
    recovery["exact_matches"][0],
    "Controller verification used a different dataset",
)

require(
    controller["recorded_episode"] == "demo_0",
    "Controller episode mismatch",
)

require(
    controller["recorded_timestep"] == 19,
    "Controller timestep mismatch",
)

require(
    controller["recorded_action_dataset"]["shape"]
    == [98, 7],
    "Unexpected recorded action schema",
)

require(
    controller["recorded_action_dataset"]["values_read"]
    is False,
    "Expert action values unexpectedly read",
)

require(
    controller["expert_action_values_read"] is False,
    "Expert actions used in controller audit",
)

print("PASS: exact recorded HDF5 recovered")
print("PASS: demo_0 timestep 19 verified")
print("PASS: recorded action schema [98,7]")
print("PASS: no expert action values read")


section("4. VERIFY RECORDED OSC_POSE CONFIGURATION")

settings = controller["recorded_controller"]

require(
    controller["recorded_robot"] == ["Panda"],
    "Unexpected recorded robot",
)

require(
    settings["type"] == "OSC_POSE",
    "Unexpected controller",
)

require(
    settings["control_delta"] is True,
    "Unexpected control mode",
)

require(
    settings["input_min"] == -1
    and settings["input_max"] == 1,
    "Unexpected input bounds",
)

require(
    settings["output_min"] ==
    [-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
    "Unexpected output minima",
)

require(
    settings["output_max"] ==
    [0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
    "Unexpected output maxima",
)

require(
    controller["recorded_control_frequency"] == 20,
    "Unexpected controller frequency",
)

require(
    controller["checkpoint_action_contract"] == {
        "chunk_size": 50,
        "n_action_steps": 1,
        "action_dimension": 7,
    },
    "Controller/checkpoint mismatch",
)

print("PASS: Panda and OSC_POSE metadata verified")
print("PASS: recorded delta control verified")
print("PASS: six controller arm bounds verified")
print("PASS: recorded frequency 20 Hz")
print("PASS: model and dataset seven-dimensional schemas")


section("5. VERIFY REPRODUCIBILITY LIMITATIONS")

images = controller["recorded_image_contract"]

require(
    images["recorded_camera_height"] == 128,
    "Unexpected recorded camera height",
)

require(
    images["recorded_camera_width"] == 128,
    "Unexpected recorded camera width",
)

require(
    set(images["recorded_camera_names"]) ==
    {"robot0_eye_in_hand", "agentview"},
    "Unexpected recorded camera names",
)

for shape in images["checkpoint_image_features"].values():
    require(
        shape == [3, 256, 256],
        "Unexpected model image feature shape",
    )

bddl = controller["bddl_references"]

require(
    bddl["hdf5_data_bddl_file_name"] !=
    bddl["env_kwargs_bddl_file_name"],
    "Expected distinct BDDL references not found",
)

require(
    controller["controller_implementation_verified"]
    is False,
    "Controller implementation prematurely verified",
)

require(
    controller["gripper_semantics_verified"] is False,
    "Gripper semantics prematurely verified",
)

require(
    controller["controller_clipping_verified"] is False,
    "Controller clipping prematurely verified",
)

require(
    controller["model_to_controller_calibration_verified"]
    is False,
    "Model calibration prematurely verified",
)

print("PASS: recorded 128x128 image contract verified")
print("PASS: model 256x256 image input contract verified")
print("PASS: differing BDDL references documented")
print("PASS: gripper semantics remain UNVERIFIED")
print("PASS: scaling/clipping remain UNVERIFIED")
print("PASS: calibration remains UNVERIFIED")


section("6. VERIFY NO UNAUTHORIZED EXECUTION")

for label, record in (
    ("initial", initial),
    ("trace", trace),
    ("recovery", recovery),
    ("controller", controller),
):
    for key in (
        "simulator_execution_performed",
        "simulator_or_robot_actions_executed",
        "simulator_actions_executed",
    ):
        if key in record:
            require(
                record[key] is False,
                f"Unexpected simulation: {label}/{key}",
            )

    for key in (
        "policy_inference_executed",
        "policy_inference_executed_this_step",
        "model_weights_loaded",
        "model_weights_loaded_this_step",
        "training_performed",
        "training_readiness",
    ):
        if key in record:
            require(
                record[key] is False,
                f"Unexpected execution: {label}/{key}",
            )

print("PASS: no simulator actions executed")
print("PASS: no model inference or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("7. SAVE FINAL BLOCK 1 SCIENTIFIC REVIEW")

review = {
    "research_day": 38,
    "block": 1,
    "status": "DAY38_BLOCK1_SOURCE_METADATA_REVIEW_PASSED",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "source_evidence_sha256": {
        name: fingerprint(path)
        for name, path in EVIDENCE.items()
    },
    "verified": {
        "smolvla_chunk_size": 50,
        "smolvla_n_action_steps": 1,
        "smolvla_action_dimension": 7,
        "policy_action_queue_source_traced": True,
        "recorded_episode": "demo_0",
        "recorded_timestep": 19,
        "recorded_actions_shape": [98, 7],
        "recorded_robot": "Panda",
        "recorded_controller": "OSC_POSE",
        "recorded_delta_control": True,
        "controller_input_min": -1,
        "controller_input_max": 1,
        "arm_output_min": settings["output_min"],
        "arm_output_max": settings["output_max"],
        "recorded_control_frequency_hz": 20,
        "recorded_camera_resolution": [128, 128],
        "checkpoint_image_resolution": [256, 256],
        "different_bddl_references_observed": True,
    },
    "limitations": {
        "simulator_controller_implementation_verified": False,
        "gripper_command_semantics_verified": False,
        "action_channel_physical_units_verified": False,
        "controller_clipping_verified": False,
        "model_to_controller_calibration_verified": False,
        "bddl_runtime_compatibility_verified": False,
        "exact_image_preprocessing_provenance_verified": False,
        "online_policy_execution_verified": False,
        "libero_rollout_executed": False,
        "libero_task_success_evaluated": False,
        "non_oracle_reasoning_generator_verified": False,
        "global_policy_input_enforcement_verified": False,
        "global_adapter_enforcement_verified": False,
    },
    "diagnostic_history": {
        "block1c":
            "Failed: bare HDF5 filename interpreted as full path",
        "block1d":
            "Recovered unique original HDF5 path and metadata",
        "block1e":
            "Failed: plain BDDL path decoded as JSON",
        "block1f_initial":
            "Failed: previous diagnostic omitted from Git allowlist",
        "block1f_corrected":
            "Passed: recorded controller metadata and schemas",
    },
    "expert_action_values_read": False,
    "simulator_actions_executed": False,
    "policy_inference_executed_this_block": False,
    "adapter_conditioning_authorized": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

save_new(
    OUTPUT,
    json.dumps(review, indent=2),
)

print("PASS: structured Block 1 review saved")


section("8. WRITE BLOCK 1 RESEARCH NOTE")

note = """# Day 38 Block 1 — SmolVLA and LIBERO Action Contract

## Objective

Determine the source-level action selection behavior of the
saved SmolVLA policy and the controller metadata associated
with the exact recorded LIBERO observation.

## Source-Level SmolVLA Findings

- Checkpoint `chunk_size`: 50
- Checkpoint `n_action_steps`: 1
- Checkpoint action feature dimension: 7
- `predict_action_chunk()` generates an action sequence.
- `select_action()` uses a queue limited by `n_action_steps`.
- Under this configuration, online selection retains one
  action from each generated chunk before requesting another.

These are verified source-level observations, not evidence
of a successful live LIBERO rollout.

## Recorded Demonstration

- Dataset: LIBERO spatial
- Task: Pick up the black bowl between the plate and the
  ramekin and place it on the plate
- Episode: `demo_0`
- Timestep: 19
- Recorded action dataset: `[98,7]`
- Original demonstration: located under
  `~/msc_thesis/data/libero/datasets/libero_spatial/`

No expert action values were accessed.

## Recorded Controller

The saved environment metadata reports:

- Robot: Panda
- Controller type: OSC_POSE
- Delta control: enabled
- Controller input limits: -1 to +1
- Six controller output limits:
  translation +/-0.05, rotation +/-0.5
- Control frequency: 20 Hz

The first six channels are structurally consistent with
OSC_POSE arm commands. The seventh channel is structurally
consistent with a gripper command. Its precise convention
and runtime transformations remain unverified.

The metadata alone does not establish the installed
robosuite controller's clipping, scaling, or execution
behavior.

## Reproducibility Details

- Recorded cameras: robot0_eye_in_hand and agentview
- Recorded image resolution: 128x128
- Checkpoint input image resolution: 256x256
- Two different BDDL filename references occur in
  the saved demonstration metadata.

Image transformation provenance and BDDL runtime
compatibility require further investigation.

## Preserved Diagnostic Failures

The investigation preserved the original unsuccessful
Block 1C and Block 1E scripts.

1. Block 1C failed because a relative filename was
   mistaken for a complete path.
2. Block 1D resolved the original HDF5 location.
3. Block 1E failed because an ordinary BDDL path was
   passed to JSON decoding.
4. The initial Block 1F retry failed because the Git
   allowlist omitted the earlier Block 1E script.
5. Corrected Block 1F completed the metadata audit.

These are experiment-implementation issues, not
evidence of a failed VLA policy or robot controller.

## Block 2 Research Questions

1. What transformations does the installed OSC_POSE
   controller apply to each of its six arm inputs?
2. How are input limits and output limits enforced?
3. What are the Panda gripper's accepted inputs,
   polarity, and clipping behavior?
4. What should happen to the 22 Day 37 seventh-channel
   predictions with absolute magnitude above 1?
5. Which transformations, if any, are required between
   SmolVLA outputs and the LIBERO action interface?
6. How should an online evaluation preserve
   `n_action_steps=1`?

## Scientific Restrictions

- Physical action units: UNVERIFIED
- Controller clipping/scaling implementation: UNVERIFIED
- Gripper command convention: UNVERIFIED
- Model-to-controller calibration: UNVERIFIED
- BDDL reconstruction compatibility: UNVERIFIED
- LIBERO task success: NOT EVALUATED
- Non-oracle reasoning generation: UNVERIFIED
- Global policy-input enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
"""

save_new(NOTE, note)

print("PASS: scientific research note saved")


section("9. VERIFY AND COMMIT EXACT RESEARCH ARTIFACTS")

require(
    len(ARTIFACTS) == 13,
    "Unexpected number of Block 1 artifacts",
)

require(
    status() == {
        "?? " + name for name in ARTIFACTS
    },
    "Unexpected repository changes before commit: "
    + repr(sorted(status())),
)

for name in sorted(ARTIFACTS):
    path = ROOT / name
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Invalid research artifact: " + name,
    )
    print("PASS:", name)

git_run("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(
    staged == ARTIFACTS,
    "Unexpected staged files",
)

git_run("diff", "--cached", "--check")
git_run("diff", "--cached", "--stat")

print("PASS: exactly 13 research artifacts staged")
print("PASS: Git whitespace validation")

git_run(
    "commit",
    "-m",
    "Day 38 Block 1: verify LIBERO action contract metadata",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 1 committed:", commit)


section("10. PUSH TO PRIVATE GITHUB")

git_run("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "GitHub push not synchronized",
)

require(
    not status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD matches origin/main")
print("PASS: clean working tree")


section("DAY 38 BLOCK 1 — FINAL STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)

print("Saved controller metadata: VERIFIED")
print("SmolVLA action queue: VERIFIED FROM SOURCE")
print("Recorded action shape: [98,7]")
print("Checkpoint predicted action shape: [1,50,7]")
print("Controller scaling implementation: UNVERIFIED")
print("Gripper semantics: UNVERIFIED")
print("Model-to-controller calibration: UNVERIFIED")
print("LIBERO task success: NOT EVALUATED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 38 BLOCK 1 RESEARCH CLOSURE COMPLETE")
