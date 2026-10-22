"""Day 38 Block 2C — offline action compatibility audit.

Execute only the isolated scale_action and format_action methods
extracted from installed robosuite source, using synthetic objects.

Analyze saved Day 37 predictions without running a simulator,
importing robosuite, loading policy weights, reading expert
actions, or performing training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from types import SimpleNamespace
import ast
import copy
import json
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROBOSUITE = (
    Path.home()
    / "miniconda3/envs/causal_vla/lib/python3.10/"
      "site-packages/robosuite"
)

BASELINE = "e506194"

SCRIPT = "experiments/day38/02c_audit_action_scaling.py"
OUTPUT = "outputs/day38/02c_action_scaling_audit.json"

PREVIOUS_FILES = {
    "experiments/day38/02_locate_controller_implementation.py",
    "experiments/day38/02b_trace_controller_scaling.py",
    "outputs/day38/02_controller_implementation_discovery.json",
    "outputs/day38/02b_controller_scaling_trace.json",
}

BASE_SOURCE = ROBOSUITE / "controllers/base_controller.py"
GRIPPER_SOURCE = (
    ROBOSUITE / "models/grippers/panda_gripper.py"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def load(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def extract_method(path, class_name, method_name):
    """Compile a single method, without importing its package."""
    tree = ast.parse(
        path.read_text(encoding="utf-8"),
        filename=str(path),
    )

    classes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == class_name
    ]

    require(
        len(classes) == 1,
        f"Expected one class {class_name}",
    )

    methods = [
        node for node in classes[0].body
        if isinstance(node, ast.FunctionDef)
        and node.name == method_name
    ]

    require(
        len(methods) == 1,
        f"Expected one {class_name}.{method_name}",
    )

    method = copy.deepcopy(methods[0])
    method.decorator_list = []

    module = ast.fix_missing_locations(
        ast.Module(body=[method], type_ignores=[])
    )

    # Only this specific method definition is compiled.
    # No robosuite module initialization occurs.
    namespace = {"np": np}

    exec(
        compile(module, str(path), "exec"),
        namespace,
    )

    return namespace[method_name], {
        "source_path": str(path),
        "source_sha256": fingerprint(path),
        "class": class_name,
        "method": method_name,
        "start_line": methods[0].lineno,
        "end_line": methods[0].end_lineno,
    }


section("DAY 38 BLOCK 2C — OFFLINE ACTION COMPATIBILITY AUDIT")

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

expected_before = {
    "?? " + item for item in PREVIOUS_FILES | {SCRIPT}
}

require(
    status() == expected_before,
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

prior = load(
    "outputs/day38/02b_controller_scaling_trace.json"
)

require(
    prior["status"] ==
    "CONTROLLER_SCALING_SOURCE_TRACE_COMPLETED",
    "Block 2B not completed",
)
require(
    prior["baseline_commit"] == BASELINE,
    "Unexpected Block 2B baseline",
)
require(
    prior["base_scale_action_located"] is True,
    "Controller scaling source not established",
)
require(
    prior["panda_format_action_located"] is True,
    "Panda gripper implementation not established",
)

for gate in ("G5", "G6", "G7"):
    require(
        prior["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

require(
    prior["adapter_conditioning_authorized"] is False
    and prior["optimizer_steps"] == 0,
    "Scientific restrictions changed",
)

controller = prior["recorded_controller"]

require(
    controller["type"] == "OSC_POSE"
    and controller["control_delta"] is True
    and controller["impedance_mode"] == "fixed",
    "Unexpected controller configuration",
)

print("PASS: Git baseline verified")
print("PASS: exact untracked artifact scope verified")
print("PASS: Block 2B source trace verified")
print("PASS: recorded OSC_POSE configuration verified")


section("1. EXECUTE ISOLATED SOURCE SCALING FUNCTION")

scale_action, scale_origin = extract_method(
    BASE_SOURCE,
    "Controller",
    "scale_action",
)

low = np.asarray(
    controller["output_min"], dtype=np.float64
)
high = np.asarray(
    controller["output_max"], dtype=np.float64
)

require(
    low.shape == high.shape == (6,),
    "Unexpected controller scaling dimensions",
)

fixture = SimpleNamespace(
    input_min=np.full(6, controller["input_min"]),
    input_max=np.full(6, controller["input_max"]),
    output_min=low,
    output_max=high,
    action_scale=None,
    action_input_transform=None,
    action_output_transform=None,
)

test_inputs = np.asarray(
    [-2.0, -1.0, -0.5, 0.0, 0.5, 2.0],
    dtype=np.float64,
)

actual = scale_action(fixture, test_inputs)

expected = (
    np.clip(test_inputs, -1.0, 1.0)
    * high
)

require(
    np.allclose(actual, expected, atol=1e-12),
    "Controller scaling formula mismatch",
)

require(
    np.allclose(
        actual,
        [-0.05, -0.05, -0.025, 0, 0.25, 0.5],
        atol=1e-12,
    ),
    "Unexpected scaling test values",
)

print("Synthetic input:", test_inputs.tolist())
print("Scaled output:", actual.tolist())
print("PASS: actual source clipping and scaling verified")
print("PASS: translation scale 0.05")
print("PASS: orientation scale 0.5")


section("2. EXECUTE ISOLATED PANDA GRIPPER FUNCTION")

format_action, gripper_origin = extract_method(
    GRIPPER_SOURCE,
    "PandaGripper",
    "format_action",
)

# Synthetic fixture speed is chosen only to demonstrate
# sign behavior; it does not claim a verified physical speed.
fixture_speed = 0.01

def test_gripper(value):
    dummy = SimpleNamespace(
        dof=1,
        speed=fixture_speed,
        current_action=np.zeros(2, dtype=np.float64),
    )

    return np.asarray(
        format_action(
            dummy,
            np.asarray([value], dtype=np.float64),
        ),
        dtype=np.float64,
    )

negative_small = test_gripper(-0.2)
negative_large = test_gripper(-1.5)
positive_small = test_gripper(0.2)
positive_large = test_gripper(1.5)
zero_result = test_gripper(0.0)

require(
    np.array_equal(negative_small, negative_large),
    "Negative commands show magnitude dependence",
)
require(
    np.array_equal(positive_small, positive_large),
    "Positive commands show magnitude dependence",
)
require(
    np.array_equal(
        negative_small,
        [fixture_speed, -fixture_speed],
    ),
    "Unexpected negative-action gripper update",
)
require(
    np.array_equal(
        positive_small,
        [-fixture_speed, fixture_speed],
    ),
    "Unexpected positive-action gripper update",
)
require(
    np.array_equal(zero_result, [0.0, 0.0]),
    "Unexpected zero-action gripper update",
)

print("Negative command fixture:", negative_small.tolist())
print("Positive command fixture:", positive_small.tolist())
print("Zero command fixture:", zero_result.tolist())
print("PASS: gripper update depends on command sign")
print("PASS: magnitude-equivalent sign tests")
print("NOTE: runtime gripper state and speed not reproduced")


section("3. AUDIT SAVED REAL SMOLVLA ACTION PREDICTIONS")

day37 = load(
    "outputs/day37/03b_normalized_policy_inference.json"
)
day37_audit = load(
    "outputs/day37/03c_normalized_action_audit.json"
)

require(
    day37["genuine_normalized_policy_inference_verified"]
    is True,
    "Day 37 normalized inference not verified",
)

result = day37["runtime_result"]

require(
    result["status"]
    == "REAL_CHECKPOINT_NORMALIZED_INFERENCE_PASSED",
    "Day 37 action generation incomplete",
)

actions = np.asarray(
    result["postprocessed_action_values"],
    dtype=np.float64,
)

require(
    actions.shape == (1, 50, 7),
    "Unexpected action prediction shape",
)
require(
    np.isfinite(actions).all(),
    "Nonfinite postprocessed predictions",
)

require(
    day37_audit["status"] ==
    "NORMALIZED_INFERENCE_ACTION_AUDIT_PASSED",
    "Independent Day 37 audit missing",
)

predictions = actions[0]
first = predictions[0]

above_limits = np.abs(predictions) > 1.0

violations = [
    int(above_limits[:, i].sum())
    for i in range(7)
]

require(
    violations == [0, 0, 0, 0, 0, 0, 22],
    "Unexpected Day 37 per-channel violation counts",
)

first_violations = [
    int(abs(value) > 1.0)
    for value in first
]

require(
    int(sum(first_violations)) == 1
    and first_violations[6] == 1,
    "Unexpected first selected action bounds",
)

print("Prediction chunk shape:", list(actions.shape))
print("Out-of-range counts across chunk:", violations)
print("First selected action:", first.tolist())
print("First-action violations:", first_violations)

print(
    "IMPORTANT: all 50 predictions are analyzed, "
    "but this is not a 50-step executed trajectory."
)


section("4. ANALYZE HYPOTHETICAL ARM SCALING")

arm_actions = predictions[:, :6]

def new_controller_fixture():
    return SimpleNamespace(
        input_min=np.full(6, -1.0),
        input_max=np.full(6, 1.0),
        output_min=low.copy(),
        output_max=high.copy(),
        action_scale=None,
        action_input_transform=None,
        action_output_transform=None,
    )

scaled = np.asarray([
    scale_action(
        new_controller_fixture(),
        action,
    )
    for action in arm_actions
])

require(
    scaled.shape == (50, 6),
    "Unexpected scaled arm-action shape",
)

require(
    np.allclose(
        scaled[:, :3],
        arm_actions[:, :3] * 0.05,
        atol=1e-12,
    ),
    "Translation scaling disagreement",
)

require(
    np.allclose(
        scaled[:, 3:6],
        arm_actions[:, 3:6] * 0.5,
        atol=1e-12,
    ),
    "Orientation scaling disagreement",
)

print("First arm input:", first[:6].tolist())
print("First arm scaled delta:", scaled[0].tolist())
print("PASS: first arm input within recorded bounds")
print("PASS: 50 arm-action scaling results finite")
print("PASS: six-channel scaling formula verified")

print(
    "NOTE: these are hypothetical controller input "
    "transformations, not executed robot displacements."
)


section("5. ANALYZE FIRST SELECTED GRIPPER COMMAND")

gripper_predictions = predictions[:, 6]
selected_gripper = float(first[6])

selected_gripper_update = test_gripper(
    selected_gripper
)

require(
    selected_gripper < -1.0,
    "Expected first prediction below gripper lower bound",
)

require(
    np.array_equal(
        selected_gripper_update,
        negative_small,
    ),
    "First gripper prediction sign transformation differs",
)

print("First selected gripper command:", selected_gripper)
print(
    "Documented gripper input range:",
    [-1.0, 1.0],
)
print(
    "Hypothetical sign-based fixture update:",
    selected_gripper_update.tolist(),
)

print(
    "BOUNDARY ISSUE: the first selected gripper "
    "prediction is below -1."
)
print(
    "The sign-based source behavior does not by itself "
    "authorize passing an out-of-range command to LIBERO."
)

print(
    "Clipping policy and model-to-controller adapter: "
    "NOT AUTHORIZED OR VALIDATED"
)


section("6. SAVE SCIENTIFIC EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 2,
    "substep": "offline_controller_action_compatibility",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "OFFLINE_ACTION_COMPATIBILITY_AUDIT_PASSED",
    "source_functions": {
        "scale_action": scale_origin,
        "panda_format_action": gripper_origin,
    },
    "scale_function_executed_with_synthetic_fixture": True,
    "gripper_function_executed_with_synthetic_fixture": True,
    "recorded_arm_input_range": [-1, 1],
    "recorded_translation_output_range": [-0.05, 0.05],
    "recorded_rotation_output_range": [-0.5, 0.5],
    "gripper_synthetic_speed": fixture_speed,
    "gripper_sign_dependence_verified_in_fixture": True,
    "source_scaling_formula_verified_in_fixture": True,
    "saved_prediction_shape": [1, 50, 7],
    "out_of_range_count_by_dimension": violations,
    "selected_first_action": first.tolist(),
    "selected_first_action_out_of_range_by_dimension":
        first_violations,
    "selected_first_arm_scaled_delta":
        scaled[0].tolist(),
    "selected_gripper_sign_fixture_update":
        selected_gripper_update.tolist(),
    "model_to_controller_adapter_verified": False,
    "runtime_controller_compatibility_verified": False,
    "gripper_runtime_physical_behavior_verified": False,
    "action_execution_authorized": False,
    "expert_action_values_read": False,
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

with (ROOT / OUTPUT).open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == expected_before | {"?? " + OUTPUT},
    "Unexpected repository changes after audit",
)

print("PASS: independent action compatibility evidence saved")
print("PASS: installed source methods tested offline")
print("PASS: original Day 37 predictions unchanged")
print("PASS: no expert action values read")
print("PASS: no model inference or simulator execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")

section("DAY 38 BLOCK 2C ACTION AUDIT COMPLETE")
