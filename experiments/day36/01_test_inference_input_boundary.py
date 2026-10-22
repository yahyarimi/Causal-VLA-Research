"""Day 36 Block 1 — genuine CPU inference-input boundary experiment.

Reprocess a real recorded LIBERO observation, construct an
allowlisted inference payload, and run negative tests against
oracle-field injection and malformed inputs.

The boundary is experimental and local to this test.
Global runtime enforcement is NOT claimed.

No SmolVLA model construction, weight loading, action
generation, reasoning conditioning, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "71ca382"
SCRIPT = "experiments/day36/01_test_inference_input_boundary.py"
OUTPUT = "outputs/day36/01_inference_input_boundary.json"

REQUIRED = {
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
    "observation.language.tokens",
    "observation.language.attention_mask",
}

DEFAULT_EXTRAS = {
    "action",
    "info",
    "next.done",
    "next.reward",
    "next.truncated",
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
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT, text=True,
        ).splitlines()
    )


def read_json(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 36 BLOCK 1 — INFERENCE INPUT BOUNDARY")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 35 closing commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository not synchronized",
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

day35 = read_json(
    "outputs/day35/04_final_gate_review.json"
)

require(
    day35["status"] == "DAY35_EVIDENCE_REVIEW_PASSED",
    "Day 35 final review incomplete",
)
require(
    day35["completed_blocks"] == [1, 2, 3, 4],
    "Day 35 research blocks not closed",
)
require(
    day35["cpu_processor_execution_verified"] is True,
    "Previous CPU processor execution not verified",
)
require(
    day35["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)
require(
    day35["adapter_conditioning_authorized"] is False,
    "Adapter conditioning unexpectedly enabled",
)

for gate in ("G5", "G6", "G7"):
    require(
        day35["gates"][gate] == "UNVERIFIED",
        "Previous research gate unexpectedly promoted",
    )

checkpoint_dir = (
    ROOT.parent / "checkpoints" / "smolvla_libero"
)
asset_dir = (
    ROOT.parent / "checkpoints" / "smolvlm_backbone_assets"
)

require(
    (checkpoint_dir / "config.json").is_file(),
    "Checkpoint configuration unavailable",
)
require(
    (asset_dir / "tokenizer.json").is_file(),
    "Local tokenizer unavailable",
)

print("PASS: Day 35 closing commit verified")
print("PASS: previous scientific evidence verified")
print("PASS: local checkpoint configuration available")
print("PASS: local tokenizer assets available")
print("PASS: no unrelated repository modifications")


section("1. EXECUTE OFFLINE CPU OBSERVATION AND BOUNDARY TESTS")

child_code = r'''
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoint_dir = Path(sys.argv[2])
asset_dir = Path(sys.argv[3])

sys.path.insert(0, str(root))

import torch

from lerobot.policies.smolvla.configuration_smolvla import (
    SmolVLAConfig,
)
from lerobot.policies.smolvla.processor_smolvla import (
    make_smolvla_pre_post_processors,
)
from src.reasoning.bound_instruction_contract import (
    read_local_observation_instruction,
)
from src.reasoning.bound_instruction_tensor_boundary import (
    build_instruction_tensor_audit,
    verify_instruction_tensor_audit,
)

required_shapes = {
    "observation.images.image": [1, 3, 256, 256],
    "observation.images.image2": [1, 3, 256, 256],
    "observation.state": [1, 8],
}

allowed_dtypes = {
    "observation.images.image": torch.float32,
    "observation.images.image2": torch.float32,
    "observation.state": torch.float32,
    "observation.language.tokens": torch.int64,
    "observation.language.attention_mask": torch.bool,
}

allowed_keys = set(allowed_dtypes)

default_extras = {
    "action",
    "info",
    "next.done",
    "next.reward",
    "next.truncated",
}

config = SmolVLAConfig.from_pretrained(
    str(checkpoint_dir)
)
config.device = "cpu"
original_model_id = config.vlm_model_name

# In-memory substitution only.
config.vlm_model_name = str(asset_dir)

preprocessor, _ = make_smolvla_pre_post_processors(
    config,
    dataset_stats=None,
)

source = json.loads(
    (
        root /
        "outputs/day31/01_instruction_acquisition_audit.json"
    ).read_text(encoding="utf-8")
)

record = read_local_observation_instruction(
    source["source_task_file"],
    source["source_episode"],
    source["source_timestep"],
)

bundle = build_instruction_tensor_audit(record)
continuity = verify_instruction_tensor_audit(bundle)

if continuity["record_to_tensor_continuity"] is not True:
    raise RuntimeError("Record-to-tensor continuity failed")

if continuity["fresh_hdf5_tensor_continuity"] is not True:
    raise RuntimeError("Fresh HDF5 tensor continuity failed")

actual_shapes = {
    name: list(value.shape)
    for name, value in bundle.observations.items()
}

if actual_shapes != required_shapes:
    raise RuntimeError("Real LIBERO observation shape mismatch")

batch = {
    name: tensor.detach().cpu().squeeze(0)
    for name, tensor in bundle.observations.items()
}

batch["task"] = (
    "pick up the black bowl between the plate "
    "and the ramekin and place it on the plate"
)

if not isinstance(batch["task"], str) or not batch["task"].strip():
    raise ValueError("Original task instruction must be nonempty")

with torch.inference_mode():
    processed = preprocessor(batch)

if not isinstance(processed, dict):
    raise TypeError("Processor did not return a dictionary")

# This is a local fail-closed boundary experiment.
# It is not installed globally into SmolVLA.

def select_inference_inputs(data):
    if not isinstance(data, dict):
        raise TypeError("Expected processor output dictionary")

    expected_source_keys = (
        allowed_keys | default_extras | {"task"}
    )

    unexpected = set(data) - expected_source_keys

    if unexpected:
        raise ValueError(
            "Unexpected inference-source keys: "
            + repr(sorted(unexpected))
        )

    missing = allowed_keys - set(data)

    if missing:
        raise ValueError(
            "Missing required inference tensors: "
            + repr(sorted(missing))
        )

    # Validate default-only fields before excluding them.
    # Populated actions or rewards fail closed.
    if data.get("action") is not None:
        raise ValueError("Action field must be None")

    info = data.get("info")

    if type(info) is not dict or info:
        raise ValueError("Info field must be empty")

    for key in ("next.done", "next.truncated"):
        if type(data.get(key)) is not bool or data[key]:
            raise ValueError(key + " must be False")

    reward = data.get("next.reward")

    if type(reward) not in (float, int) or reward != 0:
        raise ValueError("Reward field must equal zero")

    # The original task was validated before preprocessing.
    # After tokenization, 'task' is non-model metadata.
    # Its representation may change (for example, batching).
    # It must not enter the five-tensor inference payload.
    #
    # Validate language tokens and attention mask below.
    # Never forward the raw task metadata into the model.

    payload = {}

    for name, expected_dtype in allowed_dtypes.items():
        value = data[name]

        if not isinstance(value, torch.Tensor):
            raise TypeError(name + " must be a Tensor")

        if value.device.type != "cpu":
            raise ValueError(name + " must be on CPU")

        if value.dtype != expected_dtype:
            raise TypeError(
                name + " has incorrect dtype: "
                + str(value.dtype)
            )

        if name in required_shapes:
            expected_shape = required_shapes[name]

            if list(value.shape) != expected_shape:
                raise ValueError(
                    name + " has incorrect shape"
                )

        elif name == "observation.language.tokens":
            if (
                value.ndim != 2
                or value.shape[0] != 1
                or value.shape[1] < 1
                or value.shape[1] > 48
            ):
                raise ValueError("Invalid token dimensions")

        else:
            token_shape = data[
                "observation.language.tokens"
            ].shape

            if value.shape != token_shape:
                raise ValueError(
                    "Attention mask/token shape mismatch"
                )

        if value.is_floating_point():
            if not bool(torch.isfinite(value).all()):
                raise ValueError(
                    name + " has non-finite values"
                )

        payload[name] = value.detach().clone()

    if set(payload) != allowed_keys:
        raise RuntimeError("Inference output allowlist violated")

    return payload


clean = select_inference_inputs(processed)

def expect_rejection(label, modified):
    try:
        select_inference_inputs(modified)
    except (TypeError, ValueError) as error:
        return {
            "name": label,
            "status": "PASS",
            "rejected": True,
            "exception": type(error).__name__,
        }

    raise RuntimeError(
        "Unsafe input unexpectedly accepted: " + label
    )


negative_tests = []

# Attempt to inject information unavailable to a causal
# inference agent. None may pass the boundary.
injected = dict(processed)
injected["gold_reasoning"] = "use future demonstration"
negative_tests.append(
    expect_rejection("gold_reasoning_injection", injected)
)

injected = dict(processed)
injected["expert.future_actions"] = torch.ones(1, 7)
negative_tests.append(
    expect_rejection("future_expert_actions_injection", injected)
)

injected = dict(processed)
injected["action"] = torch.ones(1, 7)
negative_tests.append(
    expect_rejection("populated_action_injection", injected)
)

injected = dict(processed)
injected["next.reward"] = 100.0
negative_tests.append(
    expect_rejection("populated_reward_injection", injected)
)

injected = dict(processed)
injected["next.done"] = True
negative_tests.append(
    expect_rejection("populated_done_injection", injected)
)

injected = dict(processed)
del injected["observation.state"]
negative_tests.append(
    expect_rejection("missing_robot_state", injected)
)

injected = dict(processed)
injected["observation.state"] = torch.zeros(1, 7)
negative_tests.append(
    expect_rejection("invalid_state_shape", injected)
)

injected = dict(processed)
injected["observation.language.tokens"] = (
    processed["observation.language.tokens"].float()
)
negative_tests.append(
    expect_rejection("invalid_token_dtype", injected)
)

injected = dict(processed)
injected["observation.images.image"] = (
    processed["observation.images.image"].clone()
)
injected["observation.images.image"][0, 0, 0, 0] = float("nan")
negative_tests.append(
    expect_rejection("nonfinite_camera_pixel", injected)
)

injected = dict(processed)
injected["observation.language.attention_mask"] = (
    torch.zeros(1, 1, dtype=torch.bool)
)
negative_tests.append(
    expect_rejection("invalid_attention_mask_shape", injected)
)

# Verify the accepted payload did not retain extra fields.
for name in default_extras | {"task"}:
    if name in clean:
        raise RuntimeError(
            "Non-inference field leaked: " + name
        )

for name in allowed_keys:
    if not torch.equal(clean[name], processed[name]):
        raise RuntimeError(
            "Allowed tensor changed unexpectedly: " + name
        )

result = {
    "status": "INFERENCE_ALLOWLIST_CPU_TEST_PASSED",
    "source": "recorded LIBERO-Spatial TRAIN observation",
    "episode": str(source["source_episode"]),
    "timestep": int(source["source_timestep"]),
    "source_observation_shapes": actual_shapes,
    "source_tensor_continuity_verified": True,
    "original_task_authenticity_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "local_tokenizer_substitution_used": True,
    "original_model_id": original_model_id,
    "preprocessor_executed": True,
    "source_task_nonempty_verified": True,
    "processed_task_metadata_type": type(
        processed.get("task")
    ).__name__,
    "processed_task_metadata_is_none": (
        processed.get("task") is None
    ),
    "processed_task_metadata_preview": repr(
        processed.get("task")
    )[:250],
    "processed_task_metadata_excluded": (
        "task" not in clean
    ),
    "original_processor_output_keys": sorted(processed),
    "allowlisted_inference_keys": sorted(clean),
    "allowlisted_tensor_shapes": {
        name: list(value.shape)
        for name, value in clean.items()
    },
    "allowlisted_tensor_dtypes": {
        name: str(value.dtype)
        for name, value in clean.items()
    },
    "default_and_task_fields_excluded": True,
    "allowed_tensor_values_preserved": True,
    "negative_tests": negative_tests,
    "negative_tests_passed": len(negative_tests),
    "test_only_local_boundary": True,
    "production_enforcement_verified": False,
    "complete_model_input_schema_verified": False,
    "model_constructed": False,
    "checkpoint_loaded": False,
    "policy_inference_executed": False,
    "policy_actions_generated": False,
    "optimizer_steps": 0,
}

print("DAY36_ALLOWLIST_RESULT=" + json.dumps(result))
'''

env = os.environ.copy()
env.update({
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "PYTHONDONTWRITEBYTECODE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "WANDB_MODE": "disabled",
})

completed = subprocess.run(
    [
        sys.executable,
        "-B",
        "-c",
        child_code,
        str(ROOT),
        str(checkpoint_dir),
        str(asset_dir),
    ],
    cwd=ROOT,
    env=env,
    capture_output=True,
    text=True,
    timeout=180,
    check=False,
)

marker = "DAY36_ALLOWLIST_RESULT="
lines = [
    line[len(marker):]
    for line in completed.stdout.splitlines()
    if line.startswith(marker)
]

require(
    completed.returncode == 0 and len(lines) == 1,
    "CPU allowlist experiment failed:\n"
    + completed.stderr[-1600:]
    + "\n"
    + completed.stdout[-600:],
)

result = json.loads(lines[0])

require(
    result["status"] == "INFERENCE_ALLOWLIST_CPU_TEST_PASSED",
    "Unexpected test result",
)
require(
    set(result["allowlisted_inference_keys"]) == REQUIRED,
    "Allowlisted payload contains unexpected keys",
)
require(
    set(result["original_processor_output_keys"]) -
    REQUIRED - {"task"} == DEFAULT_EXTRAS,
    "Unexpected processor defaults",
)
require(
    result["negative_tests_passed"] == 10,
    "Some adversarial boundary tests did not pass",
)

print("PASS: real LIBERO observation loaded")
print("PASS: original task instruction validated before preprocessing")
print("PASS: actual CPU preprocessing executed")
print(
    "Processed task metadata type:",
    result["processed_task_metadata_type"],
)
print(
    "Processed task metadata is None:",
    result["processed_task_metadata_is_none"],
)
print(
    "Processed task metadata preview:",
    result["processed_task_metadata_preview"],
)
require(
    result["processed_task_metadata_excluded"] is True,
    "Task metadata leaked into inference payload",
)
print("PASS: raw task metadata excluded from inference")
print("PASS: strict five-tensor payload constructed")

for name, shape in result["allowlisted_tensor_shapes"].items():
    print("ALLOWLIST:", name, "|", shape)

print("\nAdversarial input tests:")

for test in result["negative_tests"]:
    print("PASS:", test["name"], "— rejected")

print("PASS: all 10 negative tests rejected invalid inputs")
print("PASS: placeholder fields excluded")
print("PASS: allowed tensor values preserved")

print(
    "NOTE: this is a local test boundary, "
    "not global policy enforcement."
)


section("2. INSPECT ACTION-SELECTION CALL PATH STATICALLY")

source_file = (
    ROOT.parent / "third_party/lerobot/src/lerobot/"
    "policies/smolvla/modeling_smolvla.py"
)

require(
    source_file.is_file(),
    "Installed SmolVLA policy source missing",
)

tree = ast.parse(
    source_file.read_text(encoding="utf-8")
)

policy_class = next(
    node for node in tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "SmolVLAPolicy"
)

call_path = {}

for node in policy_class.body:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        continue

    if node.name not in (
        "select_action",
        "predict_action_chunk",
        "prepare_images",
        "prepare_state",
        "forward",
    ):
        continue

    self_calls = sorted({
        called.func.attr
        for called in ast.walk(node)
        if isinstance(called, ast.Call)
        and isinstance(called.func, ast.Attribute)
        and isinstance(called.func.value, ast.Name)
        and called.func.value.id == "self"
    })

    batch_accesses = sorted({
        ast.unparse(item)[:150]
        for item in ast.walk(node)
        if isinstance(item, ast.Subscript)
        and isinstance(item.value, ast.Name)
        and item.value.id == "batch"
    })

    call_path[node.name] = {
        "line_number": node.lineno,
        "self_method_calls": self_calls,
        "direct_batch_accesses": batch_accesses,
    }

for name, entry in call_path.items():
    print("\nMETHOD:", name)
    print("  Line:", entry["line_number"])
    print("  Self calls:", entry["self_method_calls"])
    print("  Direct batch accesses:", entry["direct_batch_accesses"])

require(
    set(call_path) == {
        "select_action",
        "predict_action_chunk",
        "prepare_images",
        "prepare_state",
        "forward",
    },
    "Required action-selection interfaces missing",
)

print("PASS: five policy methods statically reviewed")
print(
    "NOTE: static call inspection does not establish "
    "complete runtime policy input compatibility."
)


section("3. SAVE BLOCK 1 EVIDENCE")

evidence = {
    "research_day": 36,
    "block": 1,
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "LOCAL_INFERENCE_BOUNDARY_TEST_PASSED",
    "cpu_test": result,
    "policy_call_path_static_review": call_path,
    "input_allowlist_verified_in_isolated_test": True,
    "injected_oracle_fields_rejected_in_test": True,
    "negative_tests_passed": 10,
    "global_policy_input_enforcement_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "complete_model_input_schema_verified": False,
    "checkpoint_architecture_compatibility_verified": False,
    "checkpoint_loaded": False,
    "model_constructed": False,
    "full_smolvla_inference_executed": False,
    "policy_actions_generated": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "runtime_instruction_authenticated": False,
    "oracle_free_runtime_dataflow_verified": False,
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
    status() == {"?? " + SCRIPT, "?? " + OUTPUT},
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

print("PASS: structured Day 36 Block 1 evidence saved")
print("PASS: only two expected artifacts present")
print("PASS: checkpoint weights not loaded")
print("PASS: no policy forward pass or robot actions")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: optimizer steps remain ZERO")

section("DAY 36 BLOCK 1 EXPERIMENT COMPLETE")
