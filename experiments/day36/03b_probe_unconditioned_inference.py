"""Day 36 Block 3 — first real unconditioned SmolVLA inference pilot.

Strictly load local checkpoint tensors into the verified meta
architecture, preprocess one real LIBERO observation, and invoke
predict_action_chunk() on CPU.

No simulator actions, expert targets, gold reasoning, adapter
conditioning, optimizer or training.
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

SCRIPT = "experiments/day36/03b_probe_unconditioned_inference.py"
EVIDENCE = "outputs/day36/03b_unconditioned_inference_pilot.json"

PRIOR = {
    "experiments/day36/03_test_real_checkpoint_loading.py",
    "outputs/day36/03_real_checkpoint_loading.json",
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


def load_json(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 36 BLOCK 3 — REAL UNCONDITIONED INFERENCE PILOT")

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
    "Repository not synchronized",
)
require(
    status() == {"?? " + item for item in PRIOR | {SCRIPT}},
    "Unexpected repository changes: " + repr(sorted(status())),
)
require(
    not (ROOT / EVIDENCE).exists(),
    "Refusing to overwrite experimental evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

loading = load_json(
    "outputs/day36/03_real_checkpoint_loading.json"
)
boundary = load_json(
    "outputs/day36/01_inference_input_boundary.json"
)

require(
    loading["strict_cpu_checkpoint_loading_verified"] is True,
    "Real checkpoint loading not verified",
)
require(
    loading["load_result"]["loaded_model_state_entries"] == 788,
    "Actual checkpoint tensor count mismatch",
)
require(
    boundary["negative_tests_passed"] == 10,
    "Inference boundary evidence incomplete",
)

for record in (loading, boundary):
    require(record["optimizer_steps"] == 0,
            "Unexpected optimizer steps")
    require(record["adapter_conditioning_authorized"] is False,
            "Adapter unexpectedly authorized")
    for gate in ("G5", "G6", "G7"):
        require(record["gates"][gate] == "UNVERIFIED",
                "Research gate unexpectedly promoted")

checkpoint_dir = Path(loading["checkpoint_path"]).parent
backbone_dir = (
    ROOT.parent / "checkpoints" / "smolvlm_backbone_assets"
)

require(
    (checkpoint_dir / "model.safetensors").is_file(),
    "Local checkpoint unavailable",
)
require(
    (backbone_dir / "tokenizer.json").is_file(),
    "Local tokenizer unavailable",
)
require(
    (backbone_dir / "config.json").is_file(),
    "Local backbone configuration unavailable",
)

memory = {}
for line in Path("/proc/meminfo").read_text().splitlines():
    if line.startswith(("MemAvailable:", "MemTotal:")):
        key, value = line.split(":", 1)
        memory[key] = int(value.strip().split()[0]) * 1024

available = memory.get("MemAvailable", 0)
minimum = 6 * 1024**3

print("PASS: strict CPU checkpoint load previously verified")
print("PASS: local inference boundary previously verified")
print("PASS: Git repository synchronized")
print("Available RAM MiB:", round(available / 1048576))


section("1. EXECUTE ISOLATED CPU POLICY INFERENCE")

child_code = r'''
import json
import resource
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoint_dir = Path(sys.argv[2])
backbone_dir = Path(sys.argv[3])

sys.path.insert(0, str(root))

result = {
    "status": "NOT_STARTED",
    "stage": "imports",
    "checkpoint_payload_loaded": False,
    "strict_checkpoint_assignment": False,
    "cpu_preprocessing_executed": False,
    "inference_allowlist_passed": False,
    "predict_action_chunk_invoked": False,
    "policy_action_chunk_generated": False,
    "policy_actions_executed_in_environment": False,
    "dataset_normalization_stats_supplied": False,
    "canonical_tokenizer_identity_verified": False,
    "runtime_task_authenticity_verified": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "adapter_conditioning_authorized": False,
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

try:
    import torch
    from safetensors.torch import load_file

    from lerobot.policies.smolvla.configuration_smolvla import (
        SmolVLAConfig,
    )
    from lerobot.policies.smolvla.modeling_smolvla import (
        SmolVLAPolicy,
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

    torch.set_num_threads(4)
    torch.manual_seed(7)

    result["stage"] = "construct_meta_model"

    config = SmolVLAConfig.from_pretrained(str(checkpoint_dir))
    config.device = "cpu"
    config.load_vlm_weights = False

    # In-memory substitution; original config remains unchanged.
    config.vlm_model_name = str(backbone_dir)

    with torch.device("meta"):
        policy = SmolVLAPolicy(config)

    result["stage"] = "load_checkpoint"

    weights = load_file(
        str(checkpoint_dir / "model.safetensors"),
        device="cpu",
    )
    result["checkpoint_payload_loaded"] = True

    require(len(weights) == 788, "Unexpected tensor count")

    incompatible = policy.load_state_dict(
        weights,
        strict=True,
        assign=True,
    )

    require(
        not incompatible.missing_keys
        and not incompatible.unexpected_keys,
        "Strict assignment returned incompatible keys",
    )

    require(
        all(
            tensor.device.type == "cpu"
            for tensor in policy.state_dict().values()
        ),
        "A model tensor is not on CPU",
    )

    result["strict_checkpoint_assignment"] = True

    policy.eval()

    result["stage"] = "construct_cpu_preprocessor"

    preprocessor, _ = make_smolvla_pre_post_processors(
        config,
        dataset_stats=None,
    )

    result["stage"] = "load_real_libero_observation"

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
    checks = verify_instruction_tensor_audit(bundle)

    require(
        checks["record_to_tensor_continuity"] is True,
        "Record/tensor continuity failed",
    )
    require(
        checks["fresh_hdf5_tensor_continuity"] is True,
        "Fresh HDF5 continuity failed",
    )

    expected_images = {
        "observation.images.image": [1, 3, 256, 256],
        "observation.images.image2": [1, 3, 256, 256],
        "observation.state": [1, 8],
    }

    for name, expected_shape in expected_images.items():
        require(
            list(bundle.observations[name].shape) == expected_shape,
            "LIBERO observation shape mismatch: " + name,
        )

    task_text = (
        "pick up the black bowl between the plate "
        "and the ramekin and place it on the plate"
    )

    batch = {
        key: value.detach().cpu().squeeze(0)
        for key, value in bundle.observations.items()
    }
    batch["task"] = task_text

    require(
        isinstance(batch["task"], str)
        and bool(batch["task"].strip()),
        "Missing original task text",
    )

    result["stage"] = "cpu_preprocessing"

    with torch.inference_mode():
        prepared = preprocessor(batch)

    result["cpu_preprocessing_executed"] = True

    require(
        isinstance(prepared, dict),
        "Processor output is not a dictionary",
    )

    result["stage"] = "validate_observation_only_allowlist"

    expected_shapes = {
        "observation.images.image": [1, 3, 256, 256],
        "observation.images.image2": [1, 3, 256, 256],
        "observation.state": [1, 8],
    }

    expected_dtypes = {
        "observation.images.image": torch.float32,
        "observation.images.image2": torch.float32,
        "observation.state": torch.float32,
        "observation.language.tokens": torch.int64,
        "observation.language.attention_mask": torch.bool,
    }

    extra_defaults = {
        "action",
        "info",
        "next.done",
        "next.reward",
        "next.truncated",
    }

    require(
        set(prepared) ==
        set(expected_dtypes) | extra_defaults | {"task"},
        "Unexpected processor output key inventory",
    )

    require(
        prepared["action"] is None,
        "An action target was present in processor output",
    )
    require(
        prepared["info"] == {},
        "Unexpected populated info field",
    )
    require(
        prepared["next.done"] is False
        and prepared["next.truncated"] is False
        and prepared["next.reward"] == 0.0,
        "Unexpected populated future-label defaults",
    )

    payload = {}

    for name, expected_dtype in expected_dtypes.items():
        tensor = prepared[name]

        require(
            isinstance(tensor, torch.Tensor)
            and tensor.device.type == "cpu"
            and tensor.dtype == expected_dtype,
            "Invalid inference tensor: " + name,
        )

        if name in expected_shapes:
            require(
                list(tensor.shape) == expected_shapes[name],
                "Invalid inference tensor shape: " + name,
            )

        if tensor.is_floating_point():
            require(
                bool(torch.isfinite(tensor).all()),
                "Nonfinite inference tensor: " + name,
            )

        payload[name] = tensor.detach().clone()

    tokens = payload["observation.language.tokens"]
    mask = payload["observation.language.attention_mask"]

    require(
        tokens.ndim == 2
        and tokens.shape[0] == 1
        and 0 < tokens.shape[1] <= 48,
        "Invalid language tokens",
    )
    require(
        mask.shape == tokens.shape,
        "Language mask dimensions do not match",
    )
    require(
        set(payload) == set(expected_dtypes),
        "An unapproved field entered inference payload",
    )

    result["inference_allowlist_passed"] = True
    result["allowed_input_keys"] = sorted(payload)
    result["language_token_count"] = int(tokens.shape[1])
    result["source_episode"] = str(source["source_episode"])
    result["source_timestep"] = int(source["source_timestep"])

    result["stage"] = "predict_action_chunk"
    result["predict_action_chunk_invoked"] = True

    with torch.inference_mode():
        action_chunk = policy.predict_action_chunk(payload)

    result["stage"] = "validate_policy_output"

    require(
        isinstance(action_chunk, torch.Tensor),
        "Policy output was not a tensor: "
        + type(action_chunk).__name__,
    )

    require(
        action_chunk.ndim >= 2,
        "Policy returned an unexpected action rank",
    )
    require(
        action_chunk.shape[0] == 1,
        "Policy returned the wrong batch size",
    )
    require(
        action_chunk.numel() > 0,
        "Policy returned an empty action tensor",
    )
    require(
        action_chunk.is_floating_point(),
        "Policy action tensor is not floating-point",
    )
    require(
        bool(torch.isfinite(action_chunk).all()),
        "Policy produced nonfinite action values",
    )

    result["policy_action_chunk_generated"] = True
    result["action_tensor_shape"] = list(action_chunk.shape)
    result["action_tensor_dtype"] = str(action_chunk.dtype)
    result["action_tensor_device"] = str(action_chunk.device)
    result["action_min"] = float(action_chunk.min().item())
    result["action_max"] = float(action_chunk.max().item())
    result["action_l2_norm"] = float(
        torch.linalg.vector_norm(action_chunk.float()).item()
    )

    result["action_values_preview"] = (
        action_chunk.detach().float().reshape(-1)[:7].tolist()
    )

    result["status"] = "REAL_UNCONDITIONED_POLICY_INFERENCE_PASSED"
    result["stage"] = "completed"

except Exception as error:
    result["status"] = "UNCONDITIONED_INFERENCE_DIAGNOSTIC_FAILED"
    result["error_type"] = type(error).__name__
    result["error_message"] = str(error)[:1300]

result["max_process_rss_kib"] = (
    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
)

print("DAY36_INFERENCE_RESULT=" + json.dumps(result), flush=True)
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

if available < minimum:
    result = {
        "status": "NOT_ATTEMPTED_INSUFFICIENT_AVAILABLE_RAM",
        "available_ram_mib": round(available / 1048576),
        "policy_action_chunk_generated": False,
    }
else:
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

        marker = "DAY36_INFERENCE_RESULT="
        lines = [
            line[len(marker):]
            for line in completed.stdout.splitlines()
            if line.startswith(marker)
        ]

        if completed.returncode == 0 and len(lines) == 1:
            result = json.loads(lines[0])
        else:
            result = {
                "status": "INFERENCE_SUBPROCESS_TERMINATED",
                "returncode": completed.returncode,
                "stderr_tail": completed.stderr[-1500:],
                "stdout_tail": completed.stdout[-600:],
                "policy_action_chunk_generated": False,
            }

    except subprocess.TimeoutExpired:
        result = {
            "status": "INFERENCE_SUBPROCESS_TIMEOUT",
            "timeout_seconds": 240,
            "policy_action_chunk_generated": False,
        }

print("Inference pilot status:", result["status"])

for key in (
    "stage",
    "checkpoint_payload_loaded",
    "strict_checkpoint_assignment",
    "cpu_preprocessing_executed",
    "inference_allowlist_passed",
    "predict_action_chunk_invoked",
    "policy_action_chunk_generated",
    "action_tensor_shape",
    "action_tensor_dtype",
    "action_tensor_device",
    "action_min",
    "action_max",
    "action_l2_norm",
    "action_values_preview",
    "error_type",
    "error_message",
    "stderr_tail",
):
    if key in result:
        print(key + ":", result[key])

if result.get("max_process_rss_kib"):
    print(
        "Peak process RSS MiB:",
        round(result["max_process_rss_kib"] / 1024),
    )


section("2. RECORD SCIENTIFIC INTERPRETATION")

success = (
    result["status"] ==
    "REAL_UNCONDITIONED_POLICY_INFERENCE_PASSED"
)

if success:
    print("PASS: actual checkpoint weights loaded")
    print("PASS: actual CPU preprocessing executed")
    print("PASS: strict five-tensor input boundary")
    print("PASS: real SmolVLA predict_action_chunk executed")
    print("PASS: finite numeric action chunk generated")
    print("NOTE: no robotic environment action was executed")
    print("NOTE: task success and action correctness unverified")
else:
    print("RESULT: inference pilot did not complete successfully")
    print("NOTE: preserve the exact failed stage for investigation")

print("Non-oracle reasoning generator: UNVERIFIED")
print("Runtime task authenticity: UNVERIFIED")
print("Canonical tokenizer provenance: UNVERIFIED")
print("Global input enforcement: UNVERIFIED")
print("Reasoning adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("3. SAVE INFERENCE PILOT EVIDENCE")

report = {
    "research_day": 36,
    "block": 3,
    "substep": "real_unconditioned_inference_pilot",
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "UNCONDITIONED_INFERENCE_PILOT_RECORDED",
    "offline_cpu_experiment": True,
    "checkpoint_loading_previously_verified": True,
    "host_ram_available_before_bytes": available,
    "result": result,
    "real_unconditioned_policy_action_generated": success,
    "robotic_task_success_evaluated": False,
    "robot_action_executed_in_environment": False,
    "action_correctness_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "oracle_free_runtime_dataflow_globally_verified": False,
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

output = ROOT / EVIDENCE
with output.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + name for name in PRIOR | {SCRIPT, EVIDENCE}
    },
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)

print("PASS: inference pilot evidence saved")
print("PASS: original checkpoint and source unchanged")
print("PASS: no unrelated repository modifications")

section("DAY 36 BLOCK 3 INFERENCE PILOT COMPLETE")
