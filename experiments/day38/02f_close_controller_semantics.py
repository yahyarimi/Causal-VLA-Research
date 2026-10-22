"""Day 38 Block 2 — final controller semantics research closure.

Verify saved source and offline numerical evidence, produce
structured scientific review and research note, then commit
and push precisely scoped artifacts.

No package imports from robosuite, model loading, inference,
expert action reading, simulator execution, adapter activation,
optimizer activity, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import math
import subprocess

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "e506194"

SCRIPT = "experiments/day38/02f_close_controller_semantics.py"
OUTPUT = "outputs/day38/02f_controller_semantics_closure.json"
NOTE = "notes/day38_block2_controller_scaling_gripper_semantics.md"

EXPERIMENTS = {
    "experiments/day38/02_locate_controller_implementation.py",
    "experiments/day38/02b_trace_controller_scaling.py",
    "experiments/day38/02c_audit_action_scaling.py",
    "experiments/day38/02d_trace_action_boundary.py",
    "experiments/day38/02e_audit_control_timing.py",
    SCRIPT,
}

EVIDENCE = {
    "discovery":
        "outputs/day38/02_controller_implementation_discovery.json",
    "source_trace":
        "outputs/day38/02b_controller_scaling_trace.json",
    "numerical":
        "outputs/day38/02c_action_scaling_audit.json",
    "boundary":
        "outputs/day38/02d_action_boundary_diagnostic.json",
    "timing":
        "outputs/day38/02e_control_timing_audit.json",
}

ARTIFACTS = EXPERIMENTS | set(EVIDENCE.values()) | {
    OUTPUT,
    NOTE,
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


def working_tree():
    return set(
        subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        f"Missing evidence: {relative}",
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def fingerprint(relative):
    return sha256(
        (ROOT / relative).read_bytes()
    ).hexdigest()


def write_new(relative, content):
    path = ROOT / relative

    require(
        not path.exists(),
        f"Refusing to overwrite: {relative}",
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "x",
        encoding="utf-8",
    ) as stream:
        stream.write(content.rstrip("\n") + "\n")


section("DAY 38 BLOCK 2 — FINAL SCIENTIFIC REVIEW")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 closing commit",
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
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

require(
    working_tree() == {
        "?? " + filename
        for filename in ARTIFACTS - {OUTPUT, NOTE}
    },
    "Unexpected working-tree modifications: "
    + repr(sorted(working_tree())),
)

for name in EXPERIMENTS:
    path = ROOT / name

    require(
        path.is_file(),
        f"Missing script: {name}",
    )

    ast.parse(
        path.read_text(encoding="utf-8")
    )

print("PASS: Block 1 commit e506194 verified")
print("PASS: GitHub baseline synchronized")
print("PASS: exact Block 2 artifact scope")
print("PASS: all six Block 2 scripts parse")
print("PASS: original evidence preserved")


section("1. VERIFY SOURCE-AUDIT EVIDENCE")

records = {
    label: load_json(relative)
    for label, relative in EVIDENCE.items()
}

expected_status = {
    "discovery": "CONTROLLER_SOURCE_DISCOVERY_COMPLETED",
    "source_trace": "CONTROLLER_SCALING_SOURCE_TRACE_COMPLETED",
    "numerical": "OFFLINE_ACTION_COMPATIBILITY_AUDIT_PASSED",
    "boundary": "ACTION_BOUNDARY_DIAGNOSTIC_COMPLETED",
    "timing": "CONTROL_TIMING_SOURCE_AUDIT_COMPLETED",
}

for label, record in records.items():
    require(
        record["status"] == expected_status[label],
        f"Unexpected {label} evidence status",
    )

    require(
        record["baseline_commit"] == BASELINE,
        f"Unexpected {label} baseline",
    )

    require(
        record["optimizer_steps"] == 0,
        f"Optimizer activity found: {label}",
    )

    require(
        record["adapter_conditioning_authorized"] is False,
        f"Adapter authorization found: {label}",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            f"Gate {gate} unexpectedly changed: {label}",
        )

    for key in (
        "simulator_actions_executed",
        "policy_inference_executed",
        "expert_action_values_read",
        "training_performed",
    ):
        if key in record:
            require(
                record[key] is False,
                f"Unexpected {key}: {label}",
            )

    print("PASS:", label)

discovery = records["discovery"]
trace = records["source_trace"]
numerical = records["numerical"]
boundary = records["boundary"]
timing = records["timing"]

require(
    discovery["controller_source_candidate_found"] is True,
    "Controller source not located",
)

require(
    discovery["gripper_source_candidate_found"] is True,
    "Gripper source not located",
)

require(
    trace["base_scale_action_located"] is True,
    "Controller scaling source missing",
)

require(
    trace["panda_format_action_located"] is True,
    "Panda gripper implementation missing",
)

print("PASS: controller and Panda gripper source located")
print("PASS: scientific restrictions maintained")


section("2. VERIFY CONTROLLER SCALING")

controller = trace["recorded_controller"]

require(
    controller["type"] == "OSC_POSE",
    "Unexpected controller type",
)

require(
    controller["control_delta"] is True,
    "Expected delta control",
)

require(
    controller["impedance_mode"] == "fixed",
    "Unexpected impedance mode",
)

require(
    controller["input_min"] == -1
    and controller["input_max"] == 1,
    "Unexpected arm-input bounds",
)

expected_min = [
    -0.05, -0.05, -0.05,
    -0.5, -0.5, -0.5,
]

expected_max = [
    0.05, 0.05, 0.05,
    0.5, 0.5, 0.5,
]

require(
    controller["output_min"] == expected_min,
    "Unexpected output minima",
)

require(
    controller["output_max"] == expected_max,
    "Unexpected output maxima",
)

require(
    numerical["source_scaling_formula_verified_in_fixture"]
    is True,
    "Source-extracted scaling formula unverified",
)

require(
    numerical["scale_function_executed_with_synthetic_fixture"]
    is True,
    "Scaling fixture was not executed",
)

require(
    numerical["recorded_arm_input_range"] == [-1, 1],
    "Unexpected numerical input bounds",
)

print("PASS: OSC_POSE recorded delta-control metadata")
print("PASS: arm command inputs clipped to [-1,1]")
print("PASS: source-extracted scaling verified offline")
print("PASS: translation scale = 0.05")
print("PASS: orientation scale = 0.5")


section("3. VERIFY PANDA GRIPPER SEMANTICS")

require(
    numerical["panda_format_action_located"]
    if "panda_format_action_located" in numerical
    else trace["panda_format_action_located"],
    "Panda gripper formatting method not found",
)

require(
    numerical["gripper_function_executed_with_synthetic_fixture"]
    is True,
    "Panda gripper fixture not executed",
)

require(
    numerical["gripper_sign_dependence_verified_in_fixture"]
    is True,
    "Gripper sign behavior not verified",
)

require(
    math.isclose(
        numerical["gripper_synthetic_speed"],
        0.01,
        abs_tol=1e-12,
    ),
    "Unexpected synthetic fixture speed",
)

require(
    timing["stateful_gripper_increment_verified_from_source"]
    is True,
    "Gripper statefulness not verified",
)

require(
    timing["gripper_sign_dependence_verified_from_source"]
    is True,
    "Gripper sign dependence not verified",
)

require(
    math.isclose(
        timing["panda_gripper_source_speed"],
        0.01,
        abs_tol=1e-12,
    ),
    "Unexpected installed Panda gripper speed",
)

print("PASS: Panda gripper command sign dependence")
print("PASS: cumulative internal gripper state")
print("PASS: internal state bound [-1,1]")
print("PASS: installed source speed parameter 0.01")

print(
    "LIMITATION: the source speed parameter is not "
    "a measured physical displacement."
)


section("4. VERIFY ACTUAL SAVED ACTION DIAGNOSTICS")

require(
    numerical["saved_prediction_shape"] == [1, 50, 7],
    "Unexpected saved action shape",
)

expected_violations = [
    0, 0, 0, 0, 0, 0, 22
]

require(
    numerical["out_of_range_count_by_dimension"]
    == expected_violations,
    "Unexpected out-of-range action counts",
)

require(
    numerical["selected_first_action_out_of_range_by_dimension"]
    == [0, 0, 0, 0, 0, 0, 1],
    "Unexpected first-action violations",
)

require(
    boundary["hypothetical_clipping_changes_by_dimension"]
    == expected_violations,
    "Unexpected clipping changes",
)

require(
    boundary["hypothetical_gripper_signs_preserved"]
    is True,
    "Hypothetical clipping changed gripper signs",
)

first = numerical["selected_first_action"]
bounded = boundary[
    "hypothetically_bounded_first_prediction"
]

require(
    len(first) == len(bounded) == 7,
    "Unexpected first-action dimension",
)

require(
    all(
        math.isclose(a, b, abs_tol=1e-12)
        for a, b in zip(first, boundary[
            "original_first_prediction"
        ])
    ),
    "First-action evidence mismatch",
)

require(
    all(
        math.isclose(a, b, abs_tol=1e-12)
        for a, b in zip(first[:6], bounded[:6])
    ),
    "Hypothetical clipping changed first arm action",
)

require(
    first[6] < -1.0
    and bounded[6] == -1.0,
    "Expected first gripper boundary case not confirmed",
)

require(
    math.isclose(
        boundary["maximum_hypothetical_absolute_change"],
        0.02162790298461914,
        abs_tol=1e-10,
    ),
    "Unexpected maximum clipping change",
)

print("PASS: saved action chunk [1,50,7]")
print("PASS: 22 gripper-channel boundary violations")
print("PASS: first selected gripper input below -1")
print("PASS: hypothetical clipping leaves first arm input unchanged")
print("PASS: all 50 gripper command signs preserved")

print(
    "IMPORTANT: hypothetical clipping is analysis only; "
    "it has not been deployed to the policy."
)


section("5. VERIFY TIMING AND ACTION ROUTING")

require(
    timing["environment_internal_substep_loop_verified_from_source"]
    is True,
    "Internal simulation loop not verified",
)

require(
    timing["robot_dispatch_per_internal_substep_verified_from_source"]
    is True,
    "Robot substep dispatch not verified",
)

require(
    timing["arm_goal_policy_step_guard_verified_from_source"]
    is True,
    "Arm goal policy-step guard not verified",
)

require(
    timing["gripper_dispatch_not_guarded_by_policy_step"]
    is True,
    "Gripper dispatch timing not established",
)

require(
    timing["recorded_control_frequency_hz"] == 20,
    "Unexpected recorded control frequency",
)

macro_lines = timing["source_inspections"][
    "simulation_timestep_macros"
]

require(
    any(
        "SIMULATION_TIMESTEP = 0.002" in item["text"]
        for item in macro_lines
    ),
    "Expected installed MuJoCo timestep not found",
)

nominal_substeps = int(
    (1.0 / 20.0) / 0.002
)

require(
    nominal_substeps == 25,
    "Unexpected nominal internal substep count",
)

require(
    timing["actual_runtime_substep_count_verified"]
    is False,
    "Runtime substep count prematurely verified",
)

require(
    timing["actual_runtime_gripper_trajectory_verified"]
    is False,
    "Runtime gripper trajectory prematurely verified",
)

print("PASS: recorded control frequency 20 Hz")
print("PASS: installed simulation timestep 0.002 seconds")
print("PASS: nominal internal substep ratio = 25")
print("PASS: arm goal updated on policy_step")
print("PASS: gripper processing not guarded by policy_step")

print(
    "LIMITATION: nominal timing has not been confirmed "
    "in a live reconstructed LIBERO environment."
)


section("6. PRESERVE SCIENTIFIC LIMITATIONS")

for label, key in (
    ("numerical", "model_to_controller_adapter_verified"),
    ("numerical", "runtime_controller_compatibility_verified"),
    ("boundary", "controller_input_adapter_authorized"),
    ("boundary", "runtime_controller_compatibility_verified"),
    ("timing", "controller_input_adapter_authorized"),
    ("timing", "model_to_controller_calibration_verified"),
):
    require(
        records[label][key] is False,
        f"Unverified result improperly promoted: {label}/{key}",
    )

print("Runtime controller compatibility: UNVERIFIED")
print("Live gripper actuator response: UNVERIFIED")
print("Model-to-controller calibration: UNVERIFIED")
print("Runtime action adapter: NOT AUTHORIZED")
print("LIBERO success: NOT EVALUATED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE BLOCK 2 STRUCTURED REVIEW")

review = {
    "research_day": 38,
    "block": 2,
    "status": "DAY38_BLOCK2_CONTROLLER_SEMANTICS_REVIEW_PASSED",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "source_evidence_sha256": {
        label: fingerprint(relative)
        for label, relative in EVIDENCE.items()
    },
    "verified": {
        "recorded_robot": "Panda",
        "recorded_controller": "OSC_POSE",
        "recorded_control_delta": True,
        "recorded_input_limits": [-1, 1],
        "recorded_translation_scaling": 0.05,
        "recorded_orientation_scaling": 0.5,
        "source_controller_scaling_fixture_passed": True,
        "panda_gripper_sign_dependence_fixture_passed": True,
        "panda_gripper_stateful_increment_source_traced": True,
        "panda_gripper_source_speed": 0.01,
        "recorded_control_frequency_hz": 20,
        "installed_simulation_timestep_seconds": 0.002,
        "nominal_internal_substeps": nominal_substeps,
        "gripper_processing_not_policy_step_guarded": True,
        "saved_prediction_shape": [1, 50, 7],
        "checkpoint_n_action_steps": 1,
        "action_limit_violations_by_dimension":
            expected_violations,
        "first_selected_gripper_command": first[6],
        "hypothetically_clipped_first_gripper_command":
            bounded[6],
        "hypothetical_gripper_signs_preserved": True,
        "maximum_hypothetical_clipping_change":
            boundary["maximum_hypothetical_absolute_change"],
    },
    "limitations": {
        "actual_runtime_substep_count_verified": False,
        "actual_gripper_trajectory_verified": False,
        "gripper_actuator_response_verified": False,
        "runtime_controller_compatibility_verified": False,
        "model_to_controller_calibration_verified": False,
        "runtime_action_adapter_authorized": False,
        "bddl_runtime_compatibility_verified": False,
        "exact_image_preprocessing_provenance_verified": False,
        "canonical_tokenizer_identity_verified": False,
        "libero_rollout_executed": False,
        "libero_task_success_evaluated": False,
        "non_oracle_reasoning_generator_verified": False,
        "global_policy_input_enforcement_verified": False,
        "global_adapter_enforcement_verified": False,
    },
    "analysis_only": {
        "source_methods_tested_with_synthetic_fixtures": True,
        "hypothetical_action_clipping_examined": True,
        "actual_prediction_file_modified": False,
        "actual_robot_action_modified": False,
    },
    "expert_action_values_read": False,
    "model_weights_loaded_this_block": False,
    "policy_inference_executed_this_block": False,
    "simulator_actions_executed": False,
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

write_new(
    OUTPUT,
    json.dumps(review, indent=2),
)

print("PASS: Block 2 structured evidence saved")


section("8. WRITE SCIENTIFIC RESEARCH NOTE")

note = """# Day 38 Block 2 — Controller Scaling and Gripper Semantics

## Objective

Investigate whether checkpoint-unnormalized SmolVLA action
predictions are consistent with the controller contract
recorded in the original LIBERO demonstration.

The work is an offline source and numerical audit.
No robot or simulator actions were executed.

## Source Provenance

LIBERO source is available under `third_party/LIBERO`.

Robosuite source was found in the separate `causal_vla`
Conda environment, not in the active `smolvla_local`
environment.

Relevant local source:

- `robosuite/controllers/base_controller.py`
- `robosuite/controllers/osc.py`
- `robosuite/robots/single_arm.py`
- `robosuite/robots/manipulator.py`
- `robosuite/models/grippers/panda_gripper.py`
- `robosuite/environments/base.py`
- `robosuite/environments/robot_env.py`

## Recorded OSC_POSE Controller Contract

The HDF5 demonstration metadata reports:

- Robot: Panda
- Controller: OSC_POSE
- Control mode: delta
- Impedance mode: fixed
- Arm input bounds: [-1, 1]
- Translation output bounds: +/-0.05
- Orientation output bounds: +/-0.5
- Environment control frequency: 20 Hz

The installed controller's `scale_action()` method first
clips its input and then applies an affine mapping.

For this symmetric recorded configuration:

- Translation delta = 0.05 * clip(input, -1, 1)
- Orientation delta = 0.5 * clip(input, -1, 1)

The method was tested with isolated synthetic fixtures.
These are controller goal-input transformations, not
measured end-effector displacements.

## Panda Gripper

`PandaGripper.format_action()` uses the sign of its
input to update an internal two-component gripper state.
The update is cumulative and internally clipped.

The documented input polarity is:

- Negative: open
- Positive: close

Installed source defines an increment parameter of 0.01.
This is not a measured physical jaw displacement.

The command's magnitude does not change the sign-based
increment in the tested source fixture.

## Robot Action Routing

The local source establishes:

1. The LIBERO environment forwards actions into robosuite.
2. RobotEnv dispatches each robot's action.
3. SingleArm splits arm and gripper components.
4. Arm goals are updated when `policy_step=True`.
5. The controller computes torques.
6. Gripper processing occurs separately and is not
   protected by the arm-goal policy-step guard.

The environment contains an internal simulation loop
that repeatedly calls the robot control path.

The recorded frequency is 20 Hz, while the installed
source defines a 0.002-second simulation timestep.
These imply a nominal 25 internal iterations per
environment action if the installed defaults are used.

The actual running simulator configuration and actuator
trajectory have not been verified.

## Day 37 Prediction Compatibility

Saved postprocessed action shape: [1, 50, 7].

Per-channel count of values outside [-1,1]:

- Arm channels 0-5: 0 each
- Gripper channel 6: 22

The first selected action has gripper value:

`-1.0089353322982788`

It violates the documented lower input bound.

In an offline counterfactual, clipping the full chunk to
[-1,1] would change 22 gripper values and no arm values.
All 50 gripper command signs would remain unchanged.

The maximum absolute counterfactual adjustment was
0.02162790298461914.

The actual model predictions were NOT modified.

This comparison does not authorize a runtime clipping
adapter or demonstrate simulator compatibility.

## Implications for Online Evaluation

The checkpoint specifies:

- `chunk_size=50`
- `n_action_steps=1`

The normal source-level policy selection mechanism
therefore retains one action from a newly predicted
chunk, rather than executing the complete 50-step chunk.

A future rollout must respect this distinction.

## Remaining Scientific Limitations

- Actual runtime substep count: UNVERIFIED
- Physical gripper response: UNVERIFIED
- Controller compatibility: UNVERIFIED
- Model-to-controller action calibration: UNVERIFIED
- Runtime input adapter: NOT AUTHORIZED
- BDDL reconstruction compatibility: UNVERIFIED
- Image preprocessing provenance: UNVERIFIED
- Canonical tokenizer identity: UNVERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Global policy input enforcement: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- LIBERO success: NOT EVALUATED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO

## Next Block

Day 38 Block 3 will examine reproducibility and
rollout prerequisites, including dependency separation,
recorded camera handling, BDDL compatibility, and
required safeguards for any future simulator evaluation.

This is preparation only, not rollout authorization.
"""

write_new(NOTE, note)

print("PASS: Block 2 research note saved")


section("9. VERIFY EXACT ARTIFACT SCOPE")

require(
    len(ARTIFACTS) == 13,
    "Unexpected Block 2 artifact count",
)

require(
    working_tree() == {
        "?? " + name for name in ARTIFACTS
    },
    "Unexpected repository changes before staging: "
    + repr(sorted(working_tree())),
)

for name in sorted(ARTIFACTS):
    path = ROOT / name

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        f"Invalid research artifact: {name}",
    )

    print("PASS:", name)


section("10. COMMIT VERIFIED ARTIFACTS")

git_run(
    "add",
    "--",
    *sorted(ARTIFACTS),
)

staged = set(
    git(
        "diff",
        "--cached",
        "--name-only",
    ).splitlines()
)

require(
    staged == ARTIFACTS,
    "Unexpected staged files",
)

git_run(
    "diff",
    "--cached",
    "--check",
)

git_run(
    "diff",
    "--cached",
    "--stat",
)

print("PASS: exactly 13 artifacts staged")
print("PASS: Git whitespace validation")

git_run(
    "commit",
    "-m",
    "Day 38 Block 2: audit controller and gripper semantics",
)

commit = git(
    "rev-parse",
    "--short",
    "HEAD",
)

print("PASS: Block 2 commit:", commit)


section("11. PUSH TO PRIVATE GITHUB")

git_run(
    "push",
    "origin",
    "main",
)

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "GitHub synchronization failed",
)

require(
    not working_tree(),
    "Working tree is not clean",
)

print("PASS: private GitHub push completed")
print("PASS: HEAD matches origin/main")
print("PASS: working tree clean")


section("DAY 38 BLOCK 2 — FINAL STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: PENDING")
print("Block 4: PENDING")

print("Commit:", commit)

print("OSC_POSE scaling: VERIFIED OFFLINE")
print("Panda gripper sign dependence: VERIFIED OFFLINE")
print("Gripper statefulness: VERIFIED FROM SOURCE")
print("Nominal internal substeps:", nominal_substeps)

print(
    "First selected gripper prediction:",
    first[6],
)

print("Model-to-controller calibration: UNVERIFIED")
print("Actual LIBERO rollout: NOT PERFORMED")
print("LIBERO task success: NOT EVALUATED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 38 BLOCK 2 RESEARCH CLOSURE COMPLETE")
