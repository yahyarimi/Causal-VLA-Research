"""Day 38 Block 2B — static controller and gripper source trace.

Inspect exact robosuite scaling, OSC_POSE, gripper, and robot
action-routing implementations from the causal_vla environment.

No robosuite imports, simulator execution, policy inference,
expert action access, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

ROBOSUITE = (
    Path.home()
    / "miniconda3/envs/causal_vla/lib/python3.10/"
      "site-packages/robosuite"
)

BASELINE = "e506194"

SCRIPT = "experiments/day38/02b_trace_controller_scaling.py"
OUTPUT = "outputs/day38/02b_controller_scaling_trace.json"

PREVIOUS_FILES = {
    "experiments/day38/02_locate_controller_implementation.py",
    "outputs/day38/02_controller_implementation_discovery.json",
}

TARGETS = {
    "controller_base":
        ROBOSUITE / "controllers/base_controller.py",
    "osc_pose":
        ROBOSUITE / "controllers/osc.py",
    "panda_gripper":
        ROBOSUITE / "models/grippers/panda_gripper.py",
    "gripper_base":
        ROBOSUITE / "models/grippers/gripper_model.py",
    "robot_single_arm":
        ROBOSUITE / "robots/single_arm.py",
    "robot_base":
        ROBOSUITE / "robots/robot.py",
    "robot_manipulator":
        ROBOSUITE / "robots/manipulator.py",
}

METHOD_NAMES = {
    "scale_action",
    "set_goal",
    "run_controller",
    "update",
    "control",
    "_pre_action",
    "grip_action",
    "format_action",
    "reset_goal",
    "control_limits",
    "clip_control",
}

SOURCE_MARKERS = (
    "np.clip",
    "scale_action",
    "input_min",
    "input_max",
    "output_min",
    "output_max",
    "control_delta",
    "goal_pos",
    "goal_ori",
    "format_action",
    "grip_action",
    "gripper_action",
    "gripper.dof",
    "np.sign",
    "self.speed",
    "action_limit",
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


def working_tree():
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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def read_json(relative):
    path = ROOT / relative

    require(
        path.is_file(),
        "Missing previous evidence: " + relative,
    )

    return json.loads(path.read_text(encoding="utf-8"))


def analyze_file(label, path):
    if not path.is_file():
        return {
            "label": label,
            "available": False,
            "path": str(path),
        }

    content = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = content.splitlines()
    tree = ast.parse(content, filename=str(path))

    methods = []

    for node in ast.walk(tree):
        if not isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            continue

        if node.name not in METHOD_NAMES:
            continue

        parents = []

        for item in ast.walk(tree):
            if (
                isinstance(item, ast.ClassDef)
                and item.lineno <= node.lineno
                and item.end_lineno >= node.end_lineno
            ):
                parents.append(item)

        parent_name = (
            min(
                parents,
                key=lambda item:
                    item.end_lineno - item.lineno,
            ).name
            if parents
            else None
        )

        source = "\n".join(
            f"{i + 1:4d}: {lines[i]}"
            for i in range(
                node.lineno - 1,
                node.end_lineno,
            )
        )

        methods.append({
            "class_name": parent_name,
            "method": node.name,
            "start_line": node.lineno,
            "end_line": node.end_lineno,
            "source": source,
        })

    methods.sort(
        key=lambda item: item["start_line"]
    )

    matching_lines = []

    for index, line in enumerate(lines):
        if any(
            marker.lower() in line.lower()
            for marker in SOURCE_MARKERS
        ):
            matching_lines.append({
                "line": index + 1,
                "text": line.strip()[:240],
            })

    return {
        "label": label,
        "available": True,
        "path": str(path),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "total_lines": len(lines),
        "methods": methods,
        "matching_line_count": len(matching_lines),
        "matching_lines": matching_lines[:100],
    }


section("DAY 38 BLOCK 2B — CONTROLLER SCALING SOURCE TRACE")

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
    working_tree() == {
        "?? " + filename
        for filename in PREVIOUS_FILES | {SCRIPT}
    },
    "Unexpected repository changes: "
    + repr(sorted(working_tree())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite experiment evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

previous = read_json(
    "outputs/day38/02_controller_implementation_discovery.json"
)

require(
    previous["status"]
    == "CONTROLLER_SOURCE_DISCOVERY_COMPLETED",
    "Block 2 source discovery not completed",
)

require(
    previous["baseline_commit"] == BASELINE,
    "Unexpected previous experiment baseline",
)

require(
    previous["controller_source_candidate_found"]
    is True,
    "OSC_POSE source not found previously",
)

require(
    previous["gripper_source_candidate_found"]
    is True,
    "Panda gripper source not found previously",
)

require(
    str(ROBOSUITE)
    in previous["candidate_robosuite_paths"],
    "Selected robosuite installation does not match discovery",
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected optimizer activity",
)

require(
    previous["adapter_conditioning_authorized"]
    is False,
    "Adapter conditioning unexpectedly authorized",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Research gate unexpectedly promoted",
    )

print("PASS: Block 1 Git baseline verified")
print("PASS: previous Block 2 source discovery verified")
print("PASS: original research files unchanged")
print("PASS: existing robosuite installation selected")
print("PASS: scientific restrictions preserved")


section("1. INSPECT BASE CONTROLLER ACTION SCALING")

results = {}

for label, path in TARGETS.items():
    results[label] = analyze_file(label, path)

base = results["controller_base"]

require(
    base["available"],
    "Robosuite base controller source missing",
)

print("Source:", base["path"])

for item in base["methods"]:
    if item["method"] in {
        "scale_action",
        "control_limits",
    }:
        print("\nMETHOD:", item["method"])
        print("Class:", item["class_name"])
        print(item["source"][:15000])

print("\nAdditional scaling references:")

for item in base["matching_lines"][:22]:
    print(f"L{item['line']}: {item['text']}")

base_methods = {
    item["method"]
    for item in base["methods"]
}

require(
    "scale_action" in base_methods,
    "Could not find actual action scaling implementation",
)

print("PASS: base-controller scaling implementation located")


section("2. INSPECT OPERATIONAL-SPACE CONTROLLER")

osc = results["osc_pose"]

require(
    osc["available"],
    "OSC_POSE implementation missing",
)

print("Source:", osc["path"])

for item in osc["methods"]:
    if item["method"] in {
        "set_goal",
        "run_controller",
        "control_limits",
    }:
        print("\nMETHOD:", item["method"])
        print("Class:", item["class_name"])
        print(item["source"][:15000])

print("\nAdditional OSC source references:")

for item in osc["matching_lines"][:30]:
    print(f"L{item['line']}: {item['text']}")

print("PASS: OSC controller source inspected")


section("3. INSPECT PANDA GRIPPER ACTION TRANSFORMATION")

gripper = results["panda_gripper"]

require(
    gripper["available"],
    "Panda gripper implementation missing",
)

print("Source:", gripper["path"])

for item in gripper["methods"]:
    if item["method"] == "format_action":
        print("\nMETHOD:", item["method"])
        print("Class:", item["class_name"])
        print(item["source"][:15000])

print("\nAdditional Panda gripper references:")

for item in gripper["matching_lines"][:25]:
    print(f"L{item['line']}: {item['text']}")

require(
    any(
        item["class_name"] == "PandaGripper"
        and item["method"] == "format_action"
        for item in gripper["methods"]
    ),
    "Could not locate PandaGripper.format_action",
)

print("PASS: PandaGripper.format_action located")


section("4. TRACE ROBOT ACTION ROUTING")

for label in (
    "robot_single_arm",
    "robot_base",
    "robot_manipulator",
):
    info = results[label]

    print("\nSOURCE:", label)
    print("Available:", info["available"])
    print("Path:", info["path"])

    if not info["available"]:
        continue

    for item in info["methods"]:
        print("\nMETHOD:", item["method"])
        print("Class:", item["class_name"])
        print(item["source"][:11000])

    print("Additional action routing references:")

    for item in info["matching_lines"][:20]:
        print(
            f"L{item['line']}: {item['text']}"
        )

print(
    "\nNOTE: static source inspection cannot establish "
    "the installed runtime's exact execution behavior."
)


section("5. CROSS-CHECK RECORDED CONTROLLER CONFIGURATION")

contract = read_json(
    "outputs/day38/01f_controller_contract_verification.json"
)

controller = contract["recorded_controller"]

require(
    controller["type"] == "OSC_POSE",
    "Unexpected recorded controller type",
)

require(
    controller["control_delta"] is True,
    "Unexpected delta-control configuration",
)

require(
    controller["input_min"] == -1
    and controller["input_max"] == 1,
    "Unexpected controller input interval",
)

require(
    controller["output_max"] == [
        0.05, 0.05, 0.05, 0.5, 0.5, 0.5
    ],
    "Unexpected controller output maximum",
)

require(
    controller["output_min"] == [
        -0.05, -0.05, -0.05, -0.5, -0.5, -0.5
    ],
    "Unexpected controller output minimum",
)

require(
    contract["recorded_action_dataset"]["shape"]
    == [98, 7],
    "Unexpected recorded action schema",
)

print("PASS: recorded OSC_POSE configuration matches Block 1")
print("PASS: Panda action dimension = 7")
print("PASS: controller arm command dimension = 6")
print("PASS: input limits and output scaling values verified")


section("6. RECORD SCIENTIFIC STATUS")

print("Controller source installation: LOCATED")
print("Base-controller scaling method: LOCATED")
print("OSC_POSE controller methods: INSPECTED")
print("PandaGripper.format_action: LOCATED")
print("Robot action routing: INSPECTED WHERE PRESENT")

print("Scaling formula interpretation: PENDING ANALYSIS")
print("Gripper polarity interpretation: PENDING ANALYSIS")
print("Clipping consequences: PENDING ANALYSIS")
print("Model-to-controller calibration: UNVERIFIED")
print("Runtime controller compatibility: UNVERIFIED")
print("Expert action values read: NO")
print("Simulator action execution: NO")
print("LIBERO task success: NOT EVALUATED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE STRUCTURED SOURCE EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 2,
    "substep": "static_controller_scaling_and_gripper_trace",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "CONTROLLER_SCALING_SOURCE_TRACE_COMPLETED",
    "previous_discovery_verified": True,
    "robosuite_source_root": str(ROBOSUITE),
    "source_inspections": results,
    "recorded_controller": controller,
    "base_scale_action_located": True,
    "panda_format_action_located": True,
    "controller_scaling_formula_validated": False,
    "gripper_polarity_validated": False,
    "gripper_input_clipping_validated": False,
    "model_to_controller_calibration_verified": False,
    "live_runtime_compatibility_verified": False,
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

with (ROOT / OUTPUT).open(
    "x", encoding="utf-8"
) as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    working_tree() == {
        "?? " + filename
        for filename in PREVIOUS_FILES | {SCRIPT, OUTPUT}
    },
    "Unexpected repository changes after source inspection",
)

print("PASS: controller scaling trace evidence saved")
print("PASS: no changes to either Conda environment")
print("PASS: no model inference or expert action retrieval")
print("PASS: no simulator execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 2B SOURCE TRACE COMPLETE")
