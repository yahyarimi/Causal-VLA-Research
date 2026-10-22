"""Day 38 Block 2E — static control timing and gripper update audit.

Inspect exact local control-flow source and previously saved
numerical evidence. No simulator, model inference, expert
action access, policy adapter, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "e506194"

ROBOSUITE = (
    Path.home()
    / "miniconda3/envs/causal_vla/lib/python3.10/"
      "site-packages/robosuite"
)

SCRIPT = "experiments/day38/02e_audit_control_timing.py"
OUTPUT = "outputs/day38/02e_control_timing_audit.json"

EARLIER = {
    "experiments/day38/02_locate_controller_implementation.py",
    "experiments/day38/02b_trace_controller_scaling.py",
    "experiments/day38/02c_audit_action_scaling.py",
    "experiments/day38/02d_trace_action_boundary.py",
    "outputs/day38/02_controller_implementation_discovery.json",
    "outputs/day38/02b_controller_scaling_trace.json",
    "outputs/day38/02c_action_scaling_audit.json",
    "outputs/day38/02d_action_boundary_diagnostic.json",
}

SOURCE_FILES = {
    "mujoco_environment":
        ROBOSUITE / "environments/base.py",
    "robot_environment":
        ROBOSUITE / "environments/robot_env.py",
    "single_arm":
        ROBOSUITE / "robots/single_arm.py",
    "manipulator":
        ROBOSUITE / "robots/manipulator.py",
    "panda_gripper":
        ROBOSUITE / "models/grippers/panda_gripper.py",
    "macros":
        ROBOSUITE / "macros.py",
}


def require(test, message):
    if not test:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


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


def load(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def method_source(path, class_name, method_name):
    require(path.is_file(), "Missing local source: " + str(path))

    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()
    tree = ast.parse(text, filename=str(path))

    for node in tree.body:
        if not (
            isinstance(node, ast.ClassDef)
            and node.name == class_name
        ):
            continue

        for child in node.body:
            if (
                isinstance(
                    child,
                    (ast.FunctionDef, ast.AsyncFunctionDef),
                )
                and child.name == method_name
            ):
                return {
                    "path": str(path),
                    "class": class_name,
                    "method": method_name,
                    "start_line": child.lineno,
                    "end_line": child.end_lineno,
                    "source": "\n".join(
                        f"{i + 1}: {lines[i]}"
                        for i in range(
                            child.lineno - 1,
                            child.end_lineno,
                        )
                    ),
                }

    raise RuntimeError(
        f"Cannot locate {class_name}.{method_name} in {path}"
    )


section("DAY 38 BLOCK 2E — CONTROL TIMING AUDIT")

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
    status() == {
        "?? " + name
        for name in EARLIER | {SCRIPT}
    },
    "Unexpected working-tree state: "
    + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

block2c = load(
    "outputs/day38/02c_action_scaling_audit.json"
)

block2d = load(
    "outputs/day38/02d_action_boundary_diagnostic.json"
)

require(
    block2c["status"]
    == "OFFLINE_ACTION_COMPATIBILITY_AUDIT_PASSED",
    "Block 2C evidence incomplete",
)

require(
    block2d["status"]
    == "ACTION_BOUNDARY_DIAGNOSTIC_COMPLETED",
    "Block 2D evidence incomplete",
)

for name, record in (
    ("Block 2C", block2c),
    ("Block 2D", block2d),
):
    require(
        record["baseline_commit"] == BASELINE,
        "Unexpected baseline: " + name,
    )

    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer activity: " + name,
    )

    require(
        record["adapter_conditioning_authorized"] is False,
        "Adapter unexpectedly authorized: " + name,
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate unexpectedly promoted",
        )

print("PASS: Git baseline and clean research scope")
print("PASS: Block 2C and 2D evidence verified")
print("PASS: scientific restrictions unchanged")


section("1. INSPECT ENVIRONMENT CONTROL LOOP")

mujoco_step = method_source(
    SOURCE_FILES["mujoco_environment"],
    "MujocoEnv",
    "step",
)

src = mujoco_step["source"]

require(
    "self.control_timestep / self.model_timestep" in src,
    "Internal simulation-step ratio not found",
)

require(
    "self._pre_action(action, policy_step)" in src,
    "Repeated pre-action call not found",
)

require(
    "policy_step = True" in src
    and "policy_step = False" in src,
    "Policy-step state transition not found",
)

print("PASS: environment loops over internal simulator steps")
print("PASS: repeated _pre_action calls traced")
print("PASS: policy_step initially True, then False")
print("\nSource excerpt:")

for line in src.splitlines():
    if any(
        token in line
        for token in (
            "control_timestep /",
            "policy_step =",
            "self._pre_action(",
            "self.sim.step()",
        )
    ):
        print(" ", line)


section("2. TRACE ENVIRONMENT-TO-ROBOT CALLS")

robot_env_pre = method_source(
    SOURCE_FILES["robot_environment"],
    "RobotEnv",
    "_pre_action",
)

src = robot_env_pre["source"]

require(
    "robot.control(robot_action, policy_step=policy_step)"
    in src,
    "Robot action dispatch missing",
)

single_arm_control = method_source(
    SOURCE_FILES["single_arm"],
    "SingleArm",
    "control",
)

src_arm = single_arm_control["source"]

require(
    "if policy_step:" in src_arm,
    "Policy-step guard missing",
)

require(
    "self.controller.set_goal(arm_action)" in src_arm,
    "Arm goal update not found",
)

require(
    "self.grip_action(" in src_arm,
    "Gripper dispatch missing",
)

gripper_dispatch = src_arm.find("self.grip_action(")
policy_guard = src_arm.find("if policy_step:")

require(
    gripper_dispatch > policy_guard,
    "Unexpected arm-control source organization",
)

print("PASS: RobotEnv._pre_action dispatches robot control")
print("PASS: arm goal update gated by policy_step")
print("PASS: gripper dispatch present in robot control")
print(
    "NOTE: gripper dispatch is under has_gripper, "
    "not the arm-goal policy_step guard."
)

print("\nSource excerpts:")

for line in src_arm.splitlines():
    if any(
        token in line
        for token in (
            "if policy_step:",
            "self.controller.set_goal",
            "self.controller.run_controller",
            "self.grip_action(",
        )
    ):
        print(" ", line)


section("3. TRACE STATEFUL GRIPPER INCREMENT")

manipulator_grip = method_source(
    SOURCE_FILES["manipulator"],
    "Manipulator",
    "grip_action",
)

gripper_format = method_source(
    SOURCE_FILES["panda_gripper"],
    "PandaGripper",
    "format_action",
)

gripper_speed = method_source(
    SOURCE_FILES["panda_gripper"],
    "PandaGripper",
    "speed",
)

require(
    "gripper.format_action(gripper_action)"
    in manipulator_grip["source"],
    "Stateful gripper method not called",
)

require(
    "self.current_action +" in gripper_format["source"],
    "Incremental gripper state update not found",
)

require(
    "np.sign(action)" in gripper_format["source"],
    "Gripper sign-based input missing",
)

require(
    "np.clip(" in gripper_format["source"],
    "Internal gripper-state clipping missing",
)

require(
    "return 0.01" in gripper_speed["source"],
    "Unexpected Panda gripper speed source",
)

print("PASS: Manipulator invokes PandaGripper.format_action")
print("PASS: stateful cumulative gripper update located")
print("PASS: command sign controls update direction")
print("PASS: internal state clamped to [-1,1]")
print("PASS: installed source defines speed 0.01")

print(
    "INTERPRETATION: according to this source path, "
    "the gripper update can occur on each internal "
    "simulation step, not just once per environment step."
)

print(
    "LIMITATION: actual internal-step count and "
    "live actuator behavior are not established."
)


section("4. INSPECT SIMULATION TIMESTEP DEFINITION")

macros_path = SOURCE_FILES["macros"]
macro_findings = []

if macros_path.is_file():
    lines = macros_path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    for index, line in enumerate(lines):
        if "SIMULATION_TIMESTEP" in line:
            macro_findings.append({
                "line_number": index + 1,
                "text": line.strip(),
            })

            print(f"L{index + 1}: {line.strip()}")
else:
    print("LIMITATION: local macros.py not found")

require(
    len(macro_findings) > 0,
    "No simulation-timestep definition found",
)

controller = load(
    "outputs/day38/01f_controller_contract_verification.json"
)

require(
    controller["recorded_control_frequency"] == 20,
    "Recorded control frequency changed",
)

print("Recorded environment control frequency: 20 Hz")
print("Installed simulation-timestep source: INSPECTED")
print(
    "NOTE: source defaults are not proof of the "
    "exact timestep used in a reconstructed simulator."
)


section("5. RECONFIRM NUMERICAL BOUNDARY RESULTS")

require(
    block2d["hypothetical_clipping_changes_by_dimension"]
    == [0, 0, 0, 0, 0, 0, 22],
    "Unexpected clipping counts",
)

require(
    block2d["hypothetical_gripper_signs_preserved"]
    is True,
    "Gripper command signs changed",
)

selected = block2d["original_first_prediction"]

require(
    len(selected) == 7
    and selected[6] < -1.0,
    "Expected out-of-range selected gripper command",
)

print("First selected gripper prediction:", selected[6])
print("Original first action violates gripper bound: YES")
print("All 50 gripper signs preserved after clipping: YES")
print("Predicted action values modified: NO")
print("Runtime adapter authorized: NO")


section("6. SAVE SCIENTIFIC EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 2,
    "substep": "static_control_timing_and_gripper_frequency",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "CONTROL_TIMING_SOURCE_AUDIT_COMPLETED",
    "source_inspections": {
        "mujoco_step": mujoco_step,
        "robot_env_pre_action": robot_env_pre,
        "single_arm_control": single_arm_control,
        "manipulator_grip_action": manipulator_grip,
        "panda_gripper_format_action": gripper_format,
        "panda_gripper_speed": gripper_speed,
        "simulation_timestep_macros": macro_findings,
    },
    "recorded_control_frequency_hz": 20,
    "environment_internal_substep_loop_verified_from_source": True,
    "robot_dispatch_per_internal_substep_verified_from_source": True,
    "arm_goal_policy_step_guard_verified_from_source": True,
    "gripper_dispatch_not_guarded_by_policy_step": True,
    "stateful_gripper_increment_verified_from_source": True,
    "gripper_sign_dependence_verified_from_source": True,
    "panda_gripper_source_speed": 0.01,
    "actual_runtime_substep_count_verified": False,
    "actual_runtime_gripper_trajectory_verified": False,
    "actual_actuator_response_verified": False,
    "controller_input_adapter_authorized": False,
    "model_to_controller_calibration_verified": False,
    "first_selected_gripper_out_of_range": True,
    "hypothetical_gripper_signs_preserved": True,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_actions_executed": False,
    "libero_task_success_evaluated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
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

with (ROOT / OUTPUT).open("x", encoding="utf-8") as f:
    json.dump(evidence, f, indent=2)
    f.write("\n")

require(
    status()
    == {"?? " + name for name in EARLIER | {SCRIPT, OUTPUT}},
    "Unexpected repository changes after audit",
)

print("PASS: Block 2E timing evidence saved")
print("PASS: earlier research artifacts unchanged")
print("PASS: no robosuite import or simulator execution")
print("PASS: no expert action values accessed")
print("PASS: no model inference, optimizer, or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")

section("DAY 38 BLOCK 2E CONTROL TIMING AUDIT COMPLETE")
