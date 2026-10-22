"""Day 36 Block 3 — actual SmolVLA checkpoint loading.

Loads checkpoint tensor payloads into CPU RAM and strictly
assigns them to a meta-constructed SmolVLAPolicy.

No GPU allocation, policy forward, action generation,
reasoning conditioning, optimizer, or training.

A separate subprocess isolates model allocation.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "3bd90ae"

SCRIPT = "experiments/day36/03_test_real_checkpoint_loading.py"
EVIDENCE = "outputs/day36/03_real_checkpoint_loading.json"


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
            cwd=ROOT, text=True
        ).splitlines()
    )


def read_json(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 36 BLOCK 3 — ACTUAL CHECKPOINT LOADING")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 closing commit"
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch"
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git repository not synchronized"
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree modifications: "
    + repr(sorted(status()))
)
require(
    not (ROOT / EVIDENCE).exists(),
    "Refusing to overwrite previous evidence"
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

b1 = read_json("outputs/day36/01_inference_input_boundary.json")
b2 = read_json("outputs/day36/02_meta_checkpoint_compatibility.json")

require(
    b1["status"] == "LOCAL_INFERENCE_BOUNDARY_TEST_PASSED",
    "Block 1 evidence incomplete"
)
require(
    b2["status"] == "META_ARCHITECTURE_DIAGNOSTIC_COMPLETED",
    "Block 2 evidence incomplete"
)
require(
    b2["architecture_key_shape_compatibility_verified"] is True,
    "Meta architecture and checkpoint did not match"
)

for record in (b1, b2):
    require(
        record["optimizer_steps"] == 0,
        "Unexpected previous optimizer steps"
    )
    require(
        record["adapter_conditioning_authorized"] is False,
        "Adapter conditioning unexpectedly authorized"
    )
    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate unexpectedly promoted"
        )

print("PASS: Block 2 closing commit verified")
print("PASS: 788/788 previous architecture matches verified")
print("PASS: prior scientific restrictions preserved")


section("1. CHECK CPU MEMORY AND LOCAL ASSETS")

checkpoint = Path(b2["checkpoint_path"])
checkpoint_dir = checkpoint.parent

backbone_dir = (
    ROOT.parent / "checkpoints" / "smolvlm_backbone_assets"
)

require(
    checkpoint.is_file() and not checkpoint.is_symlink(),
    "SmolVLA checkpoint missing"
)
require(
    checkpoint.stat().st_size == 1218047032,
    "Checkpoint file size changed"
)
require(
    (backbone_dir / "config.json").is_file(),
    "Local backbone configuration missing"
)

memory = {}

for line in Path("/proc/meminfo").read_text().splitlines():
    if line.startswith(("MemTotal:", "MemAvailable:", "SwapFree:")):
        key, value = line.split(":", 1)
        memory[key] = int(value.strip().split()[0]) * 1024

available = memory["MemAvailable"]
minimum = 6 * 1024**3

print("Checkpoint:", checkpoint)
print("Checkpoint MiB:", round(checkpoint.stat().st_size / 1048576))
print("Available host RAM MiB:", round(available / 1048576))

require(
    available >= minimum,
    "Less than 6 GiB available RAM; refusing model loading"
)

print("PASS: host RAM meets conservative loading threshold")
print("PASS: local backbone configuration exists")
print("NOTE: this test uses CPU RAM, not GPU VRAM")


section("2. LOAD REAL MODEL WEIGHTS IN AN ISOLATED PROCESS")

child_code = r'''
import json
import resource
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
checkpoint_dir = Path(sys.argv[2])
backbone_dir = Path(sys.argv[3])

sys.path.insert(0, str(root))

result = {
    "status": "NOT_ATTEMPTED",
    "config_loaded": False,
    "model_meta_constructed": False,
    "checkpoint_tensor_payload_loaded": False,
    "strict_state_dict_loading_succeeded": False,
    "assigned_model_parameters_on_cpu": False,
    "policy_eval_mode_enabled": False,
    "policy_forward_executed": False,
    "policy_actions_generated": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "adapter_conditioning_authorized": False,
}

stage = "imports"

try:
    import torch
    from safetensors.torch import load_file

    from lerobot.policies.smolvla.configuration_smolvla import (
        SmolVLAConfig,
    )
    from lerobot.policies.smolvla.modeling_smolvla import (
        SmolVLAPolicy,
    )

    stage = "configuration"

    config = SmolVLAConfig.from_pretrained(
        str(checkpoint_dir)
    )
    config.device = "cpu"
    config.load_vlm_weights = False
    config.vlm_model_name = str(backbone_dir)

    result["config_loaded"] = True
    result["pretrained_backbone_loading_disabled"] = True

    stage = "meta_model_construction"

    with torch.device("meta"):
        policy = SmolVLAPolicy(config)

    result["model_meta_constructed"] = True

    meta_state = policy.state_dict()

    if len(meta_state) != 788:
        raise RuntimeError(
            "Unexpected meta model state_dict length"
        )

    if not all(
        value.device.type == "meta"
        for value in meta_state.values()
    ):
        raise RuntimeError(
            "Model construction unexpectedly allocated real tensors"
        )

    stage = "checkpoint_tensor_deserialization"

    # This is the first experiment that actually loads
    # the checkpoint tensor payloads.
    weights = load_file(
        str(checkpoint_dir / "model.safetensors"),
        device="cpu",
    )

    result["checkpoint_tensor_payload_loaded"] = True
    result["loaded_tensor_count"] = len(weights)

    if len(weights) != 788:
        raise RuntimeError("Unexpected loaded tensor count")

    model_keys = set(meta_state)
    checkpoint_keys = set(weights)

    if model_keys != checkpoint_keys:
        raise RuntimeError(
            "Loaded checkpoint and model parameter names differ"
        )

    for name, tensor in weights.items():
        if list(tensor.shape) != list(meta_state[name].shape):
            raise RuntimeError(
                "Loaded checkpoint tensor shape mismatch: "
                + name
            )

        if tensor.device.type != "cpu":
            raise RuntimeError(
                "Checkpoint tensor unexpectedly on GPU"
            )

    result["loaded_tensor_dtype_counts"] = dict(
        Counter(str(t.dtype) for t in weights.values())
    )

    stage = "strict_model_weight_assignment"

    # assign=True uses the actual loaded tensors when
    # replacing the meta parameters, avoiding a redundant
    # full-sized destination allocation.
    incompatible = policy.load_state_dict(
        weights,
        strict=True,
        assign=True,
    )

    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Strict state_dict assignment reported missing "
            "or unexpected keys"
        )

    result["strict_state_dict_loading_succeeded"] = True

    stage = "post_assignment_validation"

    state = policy.state_dict()

    if len(state) != 788:
        raise RuntimeError(
            "Unexpected post-load state_dict length"
        )

    device_counts = Counter(
        str(tensor.device)
        for tensor in state.values()
    )

    dtype_counts = Counter(
        str(tensor.dtype)
        for tensor in state.values()
    )

    result["loaded_model_state_entries"] = len(state)
    result["loaded_model_device_counts"] = dict(device_counts)
    result["loaded_model_dtype_counts"] = dict(dtype_counts)

    if any(t.device.type != "cpu" for t in state.values()):
        raise RuntimeError(
            "Some state_dict tensors are not on CPU"
        )

    # Check selected model parameters have valid values.
    selected = [
        "model.state_proj.weight",
        "model.action_in_proj.weight",
        "model.action_out_proj.weight",
        "model.action_time_mlp_in.weight",
        "model.action_time_mlp_out.weight",
    ]

    numerical_checks = {}

    for name in selected:
        tensor = state[name]

        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(
                "Non-finite values in loaded tensor: " + name
            )

        numerical_checks[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "finite": True,
        }

    result["selected_tensor_numerical_checks"] = numerical_checks

    policy.eval()

    result["assigned_model_parameters_on_cpu"] = True
    result["policy_eval_mode_enabled"] = (
        policy.training is False
    )

    result["max_process_rss_kib"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )

    result["status"] = "STRICT_CPU_CHECKPOINT_LOAD_PASSED"

except Exception as error:
    result["status"] = "CPU_CHECKPOINT_LOAD_FAILED"
    result["failed_stage"] = stage
    result["error_type"] = type(error).__name__
    result["error_message"] = str(error)[:1100]
    result["max_process_rss_kib"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )

print("DAY36_LOAD_RESULT=" + json.dumps(result), flush=True)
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
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
})

try:
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            child_code,
            str(ROOT),
            str(checkpoint_dir),
            str(backbone_dir),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )

    marker = "DAY36_LOAD_RESULT="

    output_lines = [
        line[len(marker):]
        for line in completed.stdout.splitlines()
        if line.startswith(marker)
    ]

    if completed.returncode == 0 and len(output_lines) == 1:
        result = json.loads(output_lines[0])
    else:
        result = {
            "status": "LOAD_PROCESS_TERMINATED",
            "returncode": completed.returncode,
            "stdout_tail": completed.stdout[-500:],
            "stderr_tail": completed.stderr[-1200:],
            "checkpoint_tensor_payload_loaded": "UNKNOWN",
            "strict_state_dict_loading_succeeded": False,
            "policy_forward_executed": False,
            "policy_actions_generated": False,
        }

except subprocess.TimeoutExpired:
    result = {
        "status": "LOAD_PROCESS_TIMEOUT",
        "timeout_seconds": 240,
        "checkpoint_tensor_payload_loaded": "UNKNOWN",
        "strict_state_dict_loading_succeeded": False,
        "policy_forward_executed": False,
        "policy_actions_generated": False,
    }

print("Checkpoint loading status:", result["status"])

if result.get("failed_stage"):
    print("Failed stage:", result["failed_stage"])

if result.get("error_type"):
    print("Error type:", result["error_type"])
    print("Error:", result.get("error_message", ""))

if result.get("stderr_tail"):
    print("Process error:", result["stderr_tail"])

print(
    "Real checkpoint tensors loaded:",
    result.get("checkpoint_tensor_payload_loaded")
)
print(
    "Strict model state_dict loading:",
    result.get("strict_state_dict_loading_succeeded")
)

if result.get("loaded_model_state_entries"):
    print(
        "Loaded model state_dict entries:",
        result["loaded_model_state_entries"]
    )
    print(
        "Loaded model devices:",
        result["loaded_model_device_counts"]
    )
    print(
        "Loaded model dtypes:",
        result["loaded_model_dtype_counts"]
    )

if result.get("max_process_rss_kib"):
    print(
        "Peak process RAM MiB:",
        round(result["max_process_rss_kib"] / 1024)
    )

if result.get("selected_tensor_numerical_checks"):
    print("\nSelected weight numerical checks:")

    for name, check in result[
        "selected_tensor_numerical_checks"
    ].items():
        print(
            "PASS:", name,
            "| shape:", check["shape"],
            "| finite:", check["finite"]
        )


section("3. SAVE EXPERIMENTAL EVIDENCE")

report = {
    "research_day": 36,
    "block": 3,
    "substep": "real_checkpoint_cpu_loading",
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "CPU_CHECKPOINT_LOADING_DIAGNOSTIC_COMPLETED",
    "checkpoint_path": str(checkpoint),
    "checkpoint_bytes": checkpoint.stat().st_size,
    "host_available_memory_before_bytes": available,
    "offline_execution_requested": True,
    "cuda_disabled_for_child": True,
    "meta_model_architecture_previously_verified": True,
    "load_result": result,
    "strict_cpu_checkpoint_loading_verified": (
        result.get("status") ==
        "STRICT_CPU_CHECKPOINT_LOAD_PASSED"
    ),
    "full_policy_inference_executed": False,
    "policy_actions_generated": False,
    "full_policy_input_schema_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "global_policy_input_enforcement_verified": False,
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

evidence_path = ROOT / EVIDENCE

with evidence_path.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")

require(
    status() == {"?? " + SCRIPT, "?? " + EVIDENCE},
    "Unexpected repository changes: " + repr(sorted(status()))
)

print("PASS: Block 3 checkpoint loading evidence saved")
print("PASS: no unrelated repository changes")
print("PASS: no policy forward pass executed")
print("PASS: no policy actions generated")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: optimizer steps remain ZERO")

if report["strict_cpu_checkpoint_loading_verified"]:
    print("RESEARCH RESULT: ACTUAL CPU CHECKPOINT LOADING VERIFIED")
else:
    print("RESEARCH RESULT: CHECKPOINT LOADING REQUIRES INVESTIGATION")
    print("NOTE: failure does not invalidate earlier key/shape matching")

section("DAY 36 BLOCK 3 CHECKPOINT LOADING DIAGNOSTIC COMPLETE")
