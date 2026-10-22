"""Day 38 Block 2D — action boundary and clipping diagnostics.

Statically inspect robosuite and LIBERO environment-to-controller
routing. Compare saved model predictions with hypothetical
[-1,1] input clipping, without authorizing a runtime adapter.

No robosuite imports, simulator actions, inference, expert
actions, optimizer steps, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent

ROBOSUITE = (
    Path.home()
    / "miniconda3/envs/causal_vla/lib/python3.10/"
      "site-packages/robosuite"
)

LIBERO = THESIS / "third_party/LIBERO"

BASELINE = "e506194"

SCRIPT = "experiments/day38/02d_trace_action_boundary.py"
OUTPUT = "outputs/day38/02d_action_boundary_diagnostic.json"

PREVIOUS_FILES = {
    "experiments/day38/02_locate_controller_implementation.py",
    "experiments/day38/02b_trace_controller_scaling.py",
    "experiments/day38/02c_audit_action_scaling.py",
    "outputs/day38/02_controller_implementation_discovery.json",
    "outputs/day38/02b_controller_scaling_trace.json",
    "outputs/day38/02c_action_scaling_audit.json",
}

TARGETS = {
    "robosuite_base_environment":
        ROBOSUITE / "environments/base.py",
    "robosuite_robot_environment":
        ROBOSUITE / "environments/robot_env.py",
    "robosuite_single_arm_environment":
        ROBOSUITE / "environments/manipulation/single_arm_env.py",
    "robosuite_single_arm_robot":
        ROBOSUITE / "robots/single_arm.py",
    "robosuite_manipulator":
        ROBOSUITE / "robots/manipulator.py",
    "robosuite_panda_gripper":
        ROBOSUITE / "models/grippers/panda_gripper.py",
    "robosuite_controller_base":
        ROBOSUITE / "controllers/base_controller.py",
    "robosuite_osc":
        ROBOSUITE / "controllers/osc.py",
    "libero_environment_wrapper":
        LIBERO / "libero/libero/envs/env_wrapper.py",
    "libero_environment_domain":
        LIBERO / "libero/libero/envs/bddl_base_domain.py",
}

METHODS = {
    "step", "_pre_action", "_post_action",
    "control", "action_limits", "action_dim",
    "grip_action", "format_action", "speed",
    "set_goal", "scale_action",
}

MARKERS = (
    "np.clip",
    "np.sign",
    "action_limits",
    "action_dim",
    "grip_action",
    "format_action",
    "controller.set_goal",
    "controller.control_dim",
    "robot.control",
    ".control(",
    "env.step(",
    "super().step(",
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


def read_json(relative):
    path = ROOT / relative

    require(
        path.is_file(),
        "Required evidence unavailable: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def source_audit(path):
    if not path.is_file():
        return {
            "available": False,
            "path": str(path),
        }

    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()
    tree = ast.parse(text, filename=str(path))

    functions = []

    for class_node in [
        n for n in tree.body
        if isinstance(n, ast.ClassDef)
    ]:
        for node in class_node.body:
            if not isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef),
            ):
                continue

            if node.name not in METHODS:
                continue

            excerpt = "\n".join(
                f"{i + 1:4d}: {lines[i]}"
                for i in range(
                    node.lineno - 1,
                    min(node.end_lineno, node.lineno + 115),
                )
            )

            functions.append({
                "class_name": class_node.name,
                "name": node.name,
                "start_line": node.lineno,
                "end_line": node.end_lineno,
                "excerpt": excerpt,
                "decorators": [
                    ast.unparse(item)
                    for item in node.decorator_list
                ],
            })

    hits = []

    for index, line in enumerate(lines):
        if any(
            marker in line.lower()
            for marker in MARKERS
        ):
            hits.append({
                "line": index + 1,
                "text": line.strip()[:240],
            })

    return {
        "available": True,
        "path": str(path),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "functions": functions,
        "relevant_line_count": len(hits),
        "relevant_lines": hits[:100],
    }


section("DAY 38 BLOCK 2D — FULL ACTION BOUNDARY TRACE")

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
    "Repository is not synchronized",
)

expected_before = {
    "?? " + name
    for name in PREVIOUS_FILES | {SCRIPT}
}

require(
    working_tree() == expected_before,
    "Unexpected working-tree changes: "
    + repr(sorted(working_tree())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite prior evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

previous = read_json(
    "outputs/day38/02c_action_scaling_audit.json"
)

require(
    previous["status"]
    == "OFFLINE_ACTION_COMPATIBILITY_AUDIT_PASSED",
    "Block 2C numerical audit incomplete",
)

require(
    previous["baseline_commit"] == BASELINE,
    "Unexpected Block 2C baseline",
)

require(
    previous["out_of_range_count_by_dimension"]
    == [0, 0, 0, 0, 0, 0, 22],
    "Previous action-limit counts changed",
)

require(
    previous["selected_first_action_out_of_range_by_dimension"]
    == [0, 0, 0, 0, 0, 0, 1],
    "Unexpected first-action boundary result",
)

require(
    previous["optimizer_steps"] == 0
    and previous["adapter_conditioning_authorized"] is False,
    "Research restrictions changed",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: Block 1 Git baseline verified")
print("PASS: previous offline compatibility audit verified")
print("PASS: untracked file scope verified")
print("PASS: scientific restrictions preserved")


section("1. TRACE ENVIRONMENT-TO-ROBOT ACTION METHODS")

inspections = {}

for label, path in TARGETS.items():
    info = source_audit(path)
    inspections[label] = info

    print("\nSOURCE:", label)
    print("Available:", info["available"])
    print("Path:", path)

    if not info["available"]:
        continue

    print(
        "Relevant methods:",
        len(info["functions"]),
    )

    print(
        "Action-routing source references:",
        info["relevant_line_count"],
    )

    preferred = {
        "step", "_pre_action", "control",
        "grip_action", "format_action",
        "action_limits", "speed",
    }

    for method in info["functions"]:
        if method["name"] not in preferred:
            continue

        if label == "robosuite_panda_gripper":
            if method["class_name"] != "PandaGripper":
                continue

        print(
            "\nMETHOD:",
            method["class_name"] + "." + method["name"],
        )

        print(method["excerpt"][:4500])

    if label in (
        "robosuite_base_environment",
        "robosuite_robot_environment",
        "robosuite_single_arm_environment",
        "libero_environment_wrapper",
    ):
        print("\nACTION-ROUTING REFERENCES:")

        for line in info["relevant_lines"][:16]:
            print(
                f"L{line['line']}: {line['text']}"
            )

for required in (
    "robosuite_single_arm_robot",
    "robosuite_manipulator",
    "robosuite_panda_gripper",
    "robosuite_controller_base",
    "robosuite_osc",
):
    require(
        inspections[required]["available"],
        "Required local source missing: " + required,
    )

print("\nPASS: controller and gripper source inspected")
print("PASS: robot action routing source inspected")


section("2. VERIFY SOURCE CONTRACT ELEMENTS")

def has_method(label, class_name, name):
    return any(
        item["class_name"] == class_name
        and item["name"] == name
        for item in inspections[label]["functions"]
    )


require(
    has_method(
        "robosuite_single_arm_robot",
        "SingleArm",
        "control",
    ),
    "SingleArm.control source missing",
)

require(
    has_method(
        "robosuite_manipulator",
        "Manipulator",
        "grip_action",
    ),
    "Manipulator.grip_action source missing",
)

require(
    has_method(
        "robosuite_panda_gripper",
        "PandaGripper",
        "format_action",
    ),
    "PandaGripper.format_action source missing",
)

require(
    has_method(
        "robosuite_controller_base",
        "Controller",
        "scale_action",
    ),
    "Controller.scale_action source missing",
)

print("PASS: SingleArm.control located")
print("PASS: Manipulator.grip_action located")
print("PASS: PandaGripper.format_action located")
print("PASS: Controller.scale_action located")

print(
    "NOTE: source-level routing alone does not "
    "establish a successful runtime robot action."
)


section("3. INDEPENDENTLY AUDIT SAVED PREDICTIONS")

day37 = read_json(
    "outputs/day37/03b_normalized_policy_inference.json"
)

require(
    day37["genuine_normalized_policy_inference_verified"]
    is True,
    "Day 37 genuine inference not verified",
)

actions = np.asarray(
    day37["runtime_result"]["postprocessed_action_values"],
    dtype=np.float64,
)

require(
    actions.shape == (1, 50, 7),
    "Unexpected model prediction shape",
)

require(
    np.isfinite(actions).all(),
    "Nonfinite saved action predictions",
)

predictions = actions[0]
first = predictions[0]

clipped_candidate = np.clip(
    predictions, -1.0, 1.0
)

changed = ~np.isclose(
    predictions,
    clipped_candidate,
    atol=0.0,
    rtol=0.0,
)

changed_by_channel = [
    int(changed[:, i].sum())
    for i in range(7)
]

require(
    changed_by_channel == [0, 0, 0, 0, 0, 0, 22],
    "Unexpected clipping diagnostics",
)

first_candidate = clipped_candidate[0]

require(
    np.array_equal(
        first_candidate[:6],
        first[:6],
    ),
    "First arm command changed by hypothetical clipping",
)

require(
    first[6] < -1.0
    and first_candidate[6] == -1.0,
    "Unexpected selected gripper clipping comparison",
)

sign_equal = bool(
    np.array_equal(
        np.sign(predictions[:, 6]),
        np.sign(clipped_candidate[:, 6]),
    )
)

require(
    sign_equal,
    "Gripper command signs changed",
)

maximum_change = float(
    np.max(
        np.abs(predictions - clipped_candidate)
    )
)

print("Saved prediction shape:", list(actions.shape))
print("Original first action:", first.tolist())
print("Hypothetically bounded first action:",
      first_candidate.tolist())

print("Changed values by channel:", changed_by_channel)
print("Maximum hypothetical value change:", maximum_change)

print("All 50 gripper signs preserved:", sign_equal)
print("First six arm channels changed: NO")

print(
    "IMPORTANT: this is an offline counterfactual. "
    "The model outputs and controller inputs were not modified."
)


section("4. RECORD REMAINING IMPLEMENTATION QUESTIONS")

print("Action routing source: INSPECTED")
print("Controller scaling source: VERIFIED IN BLOCK 2C")
print("Gripper sign behavior: VERIFIED IN BLOCK 2C")
print("Hypothetical clipping effect: MEASURED OFFLINE")
print("First selected gripper bound violation: CONFIRMED")

print("Robosuite runtime integration: UNVERIFIED")
print("Controller input adapter: NOT AUTHORIZED")
print("Actual simulator control execution: NOT PERFORMED")
print("LIBERO task success: NOT EVALUATED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("5. SAVE STRUCTURED DIAGNOSTIC EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 2,
    "substep": "controller_action_boundary_trace",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "ACTION_BOUNDARY_DIAGNOSTIC_COMPLETED",
    "previous_offline_action_audit_verified": True,
    "robosuite_source_root": str(ROBOSUITE),
    "source_inspections": inspections,
    "action_shape": [1, 50, 7],
    "original_first_prediction": first.tolist(),
    "hypothetically_bounded_first_prediction":
        first_candidate.tolist(),
    "hypothetical_clipping_changes_by_dimension":
        changed_by_channel,
    "maximum_hypothetical_absolute_change":
        maximum_change,
    "hypothetical_gripper_signs_preserved":
        sign_equal,
    "first_selected_action_gripper_out_of_range": True,
    "controller_input_adapter_authorized": False,
    "runtime_controller_compatibility_verified": False,
    "actual_controller_actions_executed": False,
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
    working_tree()
    == expected_before | {"?? " + OUTPUT},
    "Unexpected repository changes after audit",
)

print("PASS: Block 2D action boundary evidence saved")
print("PASS: source files unchanged")
print("PASS: original model predictions unchanged")
print("PASS: no robosuite import or simulator execution")
print("PASS: no expert action values read")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 2D ACTION BOUNDARY TRACE COMPLETE")
