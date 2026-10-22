"""Day 38 Block 3E — synthetic observation mapping verification.

Test isolated local source functions against independent
synthetic-image and state references.

No original dataset values, checkpoint loading, simulator
execution, expert actions, adapter activation or training.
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
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "31f7b7d"

SCRIPT = "experiments/day38/03e_verify_observation_construction.py"
OUTPUT = "outputs/day38/03e_observation_construction_verification.json"

EXISTING = {
    f"experiments/day38/{name}.py"
    for name in (
        "03_audit_rollout_prerequisites",
        "03b_trace_observation_mapping",
        "03c_trace_observation_construction",
        "03d_locate_observation_bundle_producer",
    )
} | {
    f"outputs/day38/{name}.json"
    for name in (
        "03_rollout_prerequisites_audit",
        "03b_observation_mapping_trace",
        "03c_observation_construction_trace",
        "03d_observation_bundle_producer",
    )
}

BRIDGE = ROOT / "src/reasoning/libero_tensor_bridge.py"
CONTINUITY = ROOT / "src/reasoning/bound_tensor_continuity.py"

FEATURES = {
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
}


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
            cwd=ROOT, text=True,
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


def extract_function(path, name, namespace):
    """Extract and compile one local function without importing module."""
    require(path.is_file(), "Missing source: " + str(path))

    content = path.read_text(encoding="utf-8")
    tree = ast.parse(content, filename=str(path))

    matches = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == name
    ]

    require(
        len(matches) == 1,
        "Expected exactly one function: " + name,
    )

    original = matches[0]
    isolated = copy.deepcopy(original)
    isolated.decorator_list = []

    module = ast.fix_missing_locations(
        ast.Module(body=[isolated], type_ignores=[])
    )

    env = dict(namespace)

    exec(
        compile(module, str(path), "exec"),
        env,
    )

    return env[name], {
        "file": str(path),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "function": name,
        "start_line": original.lineno,
        "end_line": original.end_lineno,
    }


section("DAY 38 BLOCK 3E — OBSERVATION CONSTRUCTION VERIFICATION")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Git baseline",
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
    status() == {"?? " + name for name in EXISTING | {SCRIPT}},
    "Unexpected Git scope: " + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

prior = load(
    "outputs/day38/03d_observation_bundle_producer.json"
)

require(
    prior["status"]
    == "OBSERVATION_BUNDLE_PRODUCER_DISCOVERY_COMPLETED",
    "Block 3D discovery incomplete",
)
require(
    prior["baseline_commit"] == BASELINE,
    "Unexpected prior baseline",
)
require(
    prior["optimizer_steps"] == 0
    and prior["adapter_conditioning_authorized"] is False,
    "Scientific restrictions changed",
)

for gate in ("G5", "G6", "G7"):
    require(
        prior["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly changed",
    )

print("PASS: baseline commit 31f7b7d verified")
print("PASS: exact untracked scope verified")
print("PASS: Block 3D source discovery verified")
print("PASS: scientific restrictions preserved")


section("1. EXTRACT ORIGINAL LOCAL SOURCE FUNCTIONS")

class CurrentObservation:
    """Synthetic type placeholder for isolated source testing."""
    def __init__(self, agentview_rgb, eye_in_hand_rgb,
                 ee_states, gripper_states):
        self.agentview_rgb = agentview_rgb
        self.eye_in_hand_rgb = eye_in_hand_rgb
        self.ee_states = ee_states
        self.gripper_states = gripper_states


camera_fn, camera_info = extract_function(
    BRIDGE,
    "_prepare_camera",
    {"np": np, "torch": torch, "F": F},
)

observation_fn, observation_info = extract_function(
    BRIDGE,
    "_prepare_observations",
    {
        "np": np,
        "torch": torch,
        "CurrentObservation": CurrentObservation,
        "_prepare_camera": camera_fn,
    },
)

bound_fn, bound_info = extract_function(
    CONTINUITY,
    "_build_observation_tensors",
    {
        "np": np,
        "torch": torch,
        "_prepare_camera": camera_fn,
        "OBSERVATION_KEYS": FEATURES,
    },
)

print("PASS: original _prepare_camera extracted")
print("PASS: original _prepare_observations extracted")
print("PASS: original _build_observation_tensors extracted")
print("PASS: no research module imported")


section("2. CONSTRUCT DISTINCT SYNTHETIC CAMERA INPUTS")

rows, cols = np.indices((128, 128))

agentview = np.stack(
    [
        rows.astype(np.uint8),
        cols.astype(np.uint8),
        ((rows + cols) % 256).astype(np.uint8),
    ],
    axis=-1,
)

wrist = np.stack(
    [
        ((2 * cols) % 256).astype(np.uint8),
        ((3 * rows) % 256).astype(np.uint8),
        ((rows * 2 + cols * 3) % 256).astype(np.uint8),
    ],
    axis=-1,
)

ee = np.array([1., 2., 3., 4., 5., 6.], dtype=np.float64)
gripper = np.array([0.125, -0.625], dtype=np.float64)

source = CurrentObservation(
    agentview_rgb=agentview,
    eye_in_hand_rgb=wrist,
    ee_states=ee,
    gripper_states=gripper,
)

require(
    not np.array_equal(agentview, wrist),
    "Camera fixtures should be distinct",
)

print("PASS: two different synthetic RGB camera frames")
print("PASS: synthetic 6D end-effector state")
print("PASS: synthetic 2D gripper state")


section("3. VERIFY CAMERA RESIZING AND ORIENTATION")

def independent_camera_reference(image):
    x = torch.from_numpy(image.copy())
    x = x.permute(2, 0, 1).unsqueeze(0).float() / 255.0
    x = F.interpolate(
        x,
        size=(256, 256),
        mode="bilinear",
        align_corners=False,
    )
    return torch.flip(x, dims=(2, 3)).contiguous()


with torch.no_grad():
    actual_agent = camera_fn(agentview)
    actual_wrist = camera_fn(wrist)

expected_agent = independent_camera_reference(agentview)
expected_wrist = independent_camera_reference(wrist)

require(
    list(actual_agent.shape) == [1, 3, 256, 256],
    "Unexpected agentview tensor dimensions",
)
require(
    list(actual_wrist.shape) == [1, 3, 256, 256],
    "Unexpected wrist tensor dimensions",
)

require(
    torch.equal(actual_agent, expected_agent),
    "Agentview image transformation mismatch",
)
require(
    torch.equal(actual_wrist, expected_wrist),
    "Wrist image transformation mismatch",
)

require(
    not torch.equal(actual_agent, actual_wrist),
    "Distinct cameras were unexpectedly identical",
)

require(
    torch.isfinite(actual_agent).all().item()
    and torch.isfinite(actual_wrist).all().item(),
    "Nonfinite synthetic camera values",
)

require(
    0.0 <= actual_agent.min().item()
    and actual_agent.max().item() <= 1.0
    and 0.0 <= actual_wrist.min().item()
    and actual_wrist.max().item() <= 1.0,
    "Unexpected camera value interval",
)

print("PASS: source-extracted bilinear 128-to-256 resizing")
print("PASS: channel-first layout")
print("PASS: pixel normalization to [0,1]")
print("PASS: 180-degree spatial flipping")
print("PASS: exact synthetic camera reference parity")


section("4. VERIFY POLICY CAMERA AND STATE MAPPING")

with torch.no_grad():
    mapped = observation_fn(source)

require(
    set(mapped) == FEATURES,
    "Unexpected policy observation keys",
)

require(
    torch.equal(
        mapped["observation.images.image"],
        actual_agent,
    ),
    "Agentview-to-image mapping mismatch",
)

require(
    torch.equal(
        mapped["observation.images.image2"],
        actual_wrist,
    ),
    "Wrist-to-image2 mapping mismatch",
)

reference_state = torch.from_numpy(
    np.concatenate([ee, gripper]).astype(np.float32)
).unsqueeze(0)

require(
    torch.equal(
        mapped["observation.state"],
        reference_state,
    ),
    "Eight-dimensional state ordering mismatch",
)

require(
    list(mapped["observation.state"].shape) == [1, 8],
    "Unexpected state shape",
)

print("PASS: image maps to agentview")
print("PASS: image2 maps to eye-in-hand")
print("PASS: state = [ee_states(6), gripper_states(2)]")
print("PASS: exact synthetic state-order parity")


section("5. VERIFY SOURCE-BOUND BUNDLE PARITY")

bound_source = SimpleNamespace(
    observations=source,
)

with torch.no_grad():
    bound_observations = bound_fn(bound_source)

require(
    set(bound_observations) == FEATURES,
    "Unexpected source-bound observation keys",
)

for key in sorted(FEATURES):
    require(
        torch.equal(
            bound_observations[key],
            mapped[key],
        ),
        "Source-bound observation differs: " + key,
    )
    print("PASS: source-bound tensor parity:", key)

print("PASS: both local observation producers agree")
print("NOTE: synthetic parity does not authenticate training provenance")


section("6. SAVE SCIENTIFIC VERIFICATION")

evidence = {
    "research_day": 38,
    "block": 3,
    "substep": "synthetic_observation_construction_parity",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "LOCAL_OBSERVATION_CONSTRUCTION_PARITY_PASSED",
    "source_functions": {
        "prepare_camera": camera_info,
        "prepare_observations": observation_info,
        "build_observation_tensors": bound_info,
    },
    "synthetic_camera_input_shape": [128, 128, 3],
    "synthetic_camera_output_shape": [1, 3, 256, 256],
    "source_image_mapping": {
        "observation.images.image": "agentview_rgb",
        "observation.images.image2": "eye_in_hand_rgb",
    },
    "source_state_order": [
        "ee_states[0:6]",
        "gripper_states[0:2]",
    ],
    "bilinear_resize_fixture_verified": True,
    "spatial_flip_fixture_verified": True,
    "source_bound_tensor_parity_verified": True,
    "local_observation_construction_verified": True,
    "original_checkpoint_training_preprocessing_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "bddl_runtime_compatibility_verified": False,
    "controller_runtime_compatibility_verified": False,
    "model_to_controller_calibration_verified": False,
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
    "original_hdf5_values_read": False,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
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

output_path = ROOT / OUTPUT

with output_path.open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status()
    == {"?? " + p for p in EXISTING | {SCRIPT, OUTPUT}},
    "Unexpected repository state after verification",
)

print("PASS: structured synthetic-parity evidence saved")
print("PASS: original HDF5 values not accessed")
print("PASS: original checkpoint weights not loaded")
print("PASS: no simulator import or execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 38 BLOCK 3E OBSERVATION VERIFICATION COMPLETE")
