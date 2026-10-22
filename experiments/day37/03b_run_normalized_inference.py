"""Day 37 Block 3B — genuine checkpoint-normalized SmolVLA inference.

Strictly load pretrained weights, restore checkpoint-packaged
processors, preprocess a recorded LIBERO observation, invoke
the actual policy, and postprocess the resulting action chunk.

No LIBERO rollout, expert-action injection, gold reasoning,
adapter conditioning, optimizer or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT.parent / "checkpoints/smolvla_libero"
BACKBONE = ROOT.parent / "checkpoints/smolvlm_backbone_assets"

BASELINE = "074aa4a"

SCRIPT = "experiments/day37/03b_run_normalized_inference.py"
OUTPUT = "outputs/day37/03b_normalized_policy_inference.json"

PREFLIGHT_SCRIPT = (
    "experiments/day37/03_preflight_normalized_inference.py"
)
PREFLIGHT_OUTPUT = (
    "outputs/day37/03_preflight_normalized_inference.json"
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


section("DAY 37 BLOCK 3B — REAL NORMALIZED POLICY INFERENCE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository is not synchronized",
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite normalized inference evidence",
)

expected_untracked = {
    "?? " + PREFLIGHT_SCRIPT,
    "?? " + PREFLIGHT_OUTPUT,
    "?? " + SCRIPT,
}

require(
    status() == expected_untracked,
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

preflight_path = ROOT / PREFLIGHT_OUTPUT

require(
    preflight_path.is_file(),
    "Day 37 Block 3 preflight evidence missing; "
    "check the previous command's complete output",
)

preflight = json.loads(
    preflight_path.read_text(encoding="utf-8")
)

require(
    preflight["status"] ==
    "NORMALIZED_INFERENCE_PREFLIGHT_PASSED",
    "Preflight did not complete successfully",
)

require(
    preflight["baseline_commit"] == BASELINE,
    "Unexpected preflight baseline",
)

for key in (
    "previous_checkpoint_weight_loading_verified",
    "previous_real_unconditioned_inference_verified",
    "saved_preprocessing_parity_verified",
    "saved_action_postprocessing_parity_verified",
):
    require(
        preflight[key] is True,
        "Preflight evidence incomplete: " + key,
    )

require(
    preflight["optimizer_steps"] == 0,
    "Unexpected optimizer activity",
)

require(
    preflight["adapter_conditioning_authorized"] is False,
    "Adapter conditioning unexpectedly authorized",
)

for gate in ("G5", "G6", "G7"):
    require(
        preflight["gates"][gate] == "UNVERIFIED",
        "Research gate unexpectedly promoted",
    )

print("PASS: Block 2 closing commit verified")
print("PASS: Block 3 preflight completed")
print("PASS: prior real inference evidence verified")
print("PASS: restored processor parity evidence verified")
print("PASS: scientific restrictions preserved")


section("1. CHECK CPU MEMORY AND CHECKPOINT ASSETS")

with open("/proc/meminfo", encoding="utf-8") as stream:
    meminfo = stream.read()

available_kib = None

for line in meminfo.splitlines():
    if line.startswith("MemAvailable:"):
        available_kib = int(line.split()[1])
        break

require(
    available_kib is not None,
    "Could not determine available system memory",
)

available_mib = available_kib // 1024

print("Available RAM MiB:", available_mib)

require(
    available_mib >= 6144,
    "Insufficient available RAM for safe CPU inference",
)

for name in (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
):
    require(
        (CHECKPOINT / name).is_file(),
        "Missing checkpoint asset: " + name,
    )

require(
    (BACKBONE / "tokenizer.json").is_file(),
    "Local tokenizer assets missing",
)

print("PASS: sufficient host memory")
print("PASS: checkpoint and saved processors present")
print("PASS: local tokenizer assets present")


section("2. EXECUTE ISOLATED CPU MODEL INFERENCE")

child_code = r'''
import json
import resource
import sys
import traceback
from pathlib import Path

root = Path(sys.argv[1])
checkpoint = Path(sys.argv[2])
backbone = Path(sys.argv[3])

sys.path.insert(0, str(root))

result = {
    "status": "NOT_STARTED",
    "stage": "imports",
    "checkpoint_payload_loaded": False,
    "strict_checkpoint_assignment": False,
    "serialized_preprocessor_restored": False,
    "serialized_postprocessor_restored": False,
    "cpu_preprocessing_executed": False,
    "input_allowlist_passed": False,
    "saved_state_normalization_verified": False,
    "predict_action_chunk_invoked": False,
    "raw_action_chunk_generated": False,
    "saved_action_postprocessing_executed": False,
    "action_postprocessing_formula_verified": False,
    "policy_actions_executed_in_environment": False,
    "expert_actions_supplied": False,
    "gold_reasoning_supplied": False,
    "dataset_reward_supplied": False,
    "adapter_conditioning_authorized": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def summarize(tensor):
    tensor = tensor.detach().cpu().float()

    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "minimum": float(tensor.min().item()),
        "maximum": float(tensor.max().item()),
        "l2_norm": float(
            tensor.square().sum().sqrt().item()
        ),
        "first_action": (
            tensor[0, 0].tolist()
        ),
        "all_finite": bool(
            torch.isfinite(tensor).all()
        ),
    }

try:
    import torch
    from safetensors.torch import load_file

    from lerobot.processor import DataProcessorPipeline

    from lerobot.policies.smolvla.configuration_smolvla import (
        SmolVLAConfig,
    )

    from lerobot.policies.smolvla.modeling_smolvla import (
        SmolVLAPolicy,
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

    result["seed"] = 7

    result["stage"] = "load_checkpoint_configuration"

    config = SmolVLAConfig.from_pretrained(
        str(checkpoint)
    )

    config.device = "cpu"
    config.vlm_model_name = str(backbone)
    config.load_vlm_weights = False

    result["stage"] = "construct_meta_policy"

    with torch.device("meta"):
        policy = SmolVLAPolicy(config)

    require(
        len(policy.state_dict()) == 788,
        "Unexpected model state_dict inventory",
    )

    result["stage"] = "strict_cpu_checkpoint_loading"

    weights = load_file(
        str(checkpoint / "model.safetensors"),
        device="cpu",
    )

    require(
        len(weights) == 788,
        "Unexpected checkpoint tensor inventory",
    )

    policy.load_state_dict(
        weights,
        strict=True,
        assign=True,
    )

    result["checkpoint_payload_loaded"] = True
    result["strict_checkpoint_assignment"] = True

    require(
        all(
            tensor.device.type == "cpu"
            for tensor in policy.state_dict().values()
        ),
        "Non-CPU model state detected",
    )

    policy.eval()

    del weights

    result["loaded_model_state_entries"] = len(
        policy.state_dict()
    )

    result["stage"] = "restore_saved_preprocessor"

    preprocessor = DataProcessorPipeline.from_pretrained(
        str(checkpoint),
        config_filename="policy_preprocessor.json",
        local_files_only=True,
        overrides={
            "device_processor": {
                "device": "cpu",
            },
            "tokenizer_processor": {
                "tokenizer_name": str(backbone),
            },
        },
    )

    result["serialized_preprocessor_restored"] = True

    result["stage"] = "restore_saved_postprocessor"

    postprocessor = DataProcessorPipeline.from_pretrained(
        str(checkpoint),
        config_filename="policy_postprocessor.json",
        local_files_only=True,
        overrides={
            "device_processor": {
                "device": "cpu",
            },
        },
    )

    result["serialized_postprocessor_restored"] = True

    result["stage"] = "verify_checkpoint_statistics"

    saved_pre_stats = load_file(
        str(
            checkpoint /
            "policy_preprocessor_step_5_normalizer_processor.safetensors"
        ),
        device="cpu",
    )

    saved_post_stats = load_file(
        str(
            checkpoint /
            "policy_postprocessor_step_1_unnormalizer_processor.safetensors"
        ),
        device="cpu",
    )

    expected_stats = {
        "observation.state.mean",
        "observation.state.std",
        "action.mean",
        "action.std",
    }

    require(
        set(saved_pre_stats) == expected_stats,
        "Unexpected preprocessor statistics keys",
    )

    require(
        set(saved_post_stats) == expected_stats,
        "Unexpected postprocessor statistics keys",
    )

    for name in expected_stats:
        require(
            torch.equal(
                saved_pre_stats[name],
                saved_post_stats[name],
            ),
            "Saved pre/post statistics differ: " + name,
        )

    result["stage"] = "load_recorded_libero_observation"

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

    require(
        continuity["record_to_tensor_continuity"] is True,
        "Recorded observation continuity failed",
    )

    require(
        continuity["fresh_hdf5_tensor_continuity"] is True,
        "Fresh recorded HDF5 continuity failed",
    )

    allowed_keys = {
        "observation.images.image",
        "observation.images.image2",
        "observation.state",
        "observation.language.tokens",
        "observation.language.attention_mask",
    }

    raw_observation = {
        name: tensor.detach().cpu().squeeze(0)
        for name, tensor in bundle.observations.items()
    }

    # Diagnostic task string from the recorded demonstration.
    # Independent live instruction authentication is not claimed.
    raw_observation["task"] = (
        "pick up the black bowl between the plate "
        "and the ramekin and place it on the plate"
    )

    original_state = (
        bundle.observations["observation.state"]
        .detach().cpu().float()
    )

    require(
        list(original_state.shape) == [1, 8],
        "Unexpected raw LIBERO state shape",
    )

    result["stage"] = "execute_saved_preprocessing"

    with torch.inference_mode():
        prepared = preprocessor(raw_observation)

    result["cpu_preprocessing_executed"] = True

    require(
        allowed_keys.issubset(prepared.keys()),
        "Missing required policy inputs",
    )

    payload = {
        name: prepared[name]
        for name in sorted(allowed_keys)
    }

    require(
        set(payload) == allowed_keys,
        "Input allowlist mismatch",
    )

    require(
        all(
            isinstance(value, torch.Tensor)
            for value in payload.values()
        ),
        "Non-tensor inference input detected",
    )

    require(
        list(payload["observation.state"].shape) == [1, 8],
        "Incorrect normalized robot state shape",
    )

    require(
        list(payload["observation.language.tokens"].shape)[0] == 1,
        "Incorrect task token batch",
    )

    require(
        not any(
            field in payload
            for field in (
                "action",
                "reward",
                "reasoning",
                "gold_reasoning",
                "expert_action",
            )
        ),
        "Forbidden oracle/target field in inference input",
    )

    result["input_allowlist_passed"] = True
    result["allowed_input_keys"] = sorted(allowed_keys)

    result["stage"] = "check_state_normalization"

    state_mean = saved_pre_stats[
        "observation.state.mean"
    ]

    state_std = saved_pre_stats[
        "observation.state.std"
    ]

    expected_state = (
        original_state - state_mean
    ) / (state_std + 1e-8)

    normalized_state = payload[
        "observation.state"
    ].detach().cpu().float()

    require(
        torch.allclose(
            normalized_state,
            expected_state,
            rtol=1e-5,
            atol=1e-5,
        ),
        "Restored state normalization formula mismatch",
    )

    result["saved_state_normalization_verified"] = True

    result["state_normalization_max_abs_error"] = float(
        (
            normalized_state - expected_state
        ).abs().max().item()
    )

    result["state_normalization_changes_observation"] = (
        not torch.equal(
            normalized_state,
            original_state,
        )
    )

    result["stage"] = "execute_real_policy"

    with torch.inference_mode():
        raw_actions = policy.predict_action_chunk(payload)

    result["predict_action_chunk_invoked"] = True

    require(
        isinstance(raw_actions, torch.Tensor),
        "Policy did not return a tensor",
    )

    require(
        list(raw_actions.shape) == [1, 50, 7],
        "Unexpected raw policy action shape",
    )

    require(
        raw_actions.device.type == "cpu",
        "Unexpected policy action device",
    )

    require(
        bool(torch.isfinite(raw_actions).all()),
        "Nonfinite raw policy predictions",
    )

    result["raw_action_chunk_generated"] = True
    result["raw_action"] = summarize(raw_actions)

    result["stage"] = "execute_saved_action_postprocessing"

    with torch.inference_mode():
        transition = postprocessor({
            "action": raw_actions.detach().clone(),
        })

    require(
        isinstance(transition, dict),
        "Saved postprocessor did not return a dictionary",
    )

    require(
        "action" in transition,
        "Saved postprocessor omitted the action",
    )

    final_actions = transition["action"]

    require(
        isinstance(final_actions, torch.Tensor),
        "Postprocessed action is not a tensor",
    )

    require(
        list(final_actions.shape) == [1, 50, 7],
        "Unexpected postprocessed action shape",
    )

    require(
        bool(torch.isfinite(final_actions).all()),
        "Nonfinite postprocessed policy actions",
    )

    result["saved_action_postprocessing_executed"] = True

    action_mean = saved_post_stats["action.mean"]
    action_std = saved_post_stats["action.std"]

    expected_actions = (
        raw_actions.detach().cpu().float()
        * action_std
        + action_mean
    )

    formula_error = float(
        (
            final_actions.detach().cpu().float()
            - expected_actions
        ).abs().max().item()
    )

    formula_matches = bool(
        torch.allclose(
            final_actions.detach().cpu().float(),
            expected_actions,
            rtol=1e-5,
            atol=1e-5,
        )
    )

    require(
        formula_matches,
        "Saved action postprocessing formula mismatch",
    )

    result["action_postprocessing_formula_verified"] = True
    result["action_postprocessing_max_abs_error"] = formula_error
    result["postprocessed_action"] = summarize(final_actions)

    result["raw_postprocessed_max_abs_difference"] = float(
        (
            final_actions.detach().cpu().float()
            - raw_actions.detach().cpu().float()
        ).abs().max().item()
    )

    result["raw_postprocessed_values_differ"] = bool(
        not torch.equal(
            final_actions.detach().cpu(),
            raw_actions.detach().cpu(),
        )
    )

    # Store numeric results for future reproducibility checks.
    # These are predictions, not expert labels.
    result["raw_action_values"] = (
        raw_actions.detach().cpu().float().tolist()
    )
    result["postprocessed_action_values"] = (
        final_actions.detach().cpu().float().tolist()
    )

    result["stage"] = "completed"
    result["status"] = "REAL_CHECKPOINT_NORMALIZED_INFERENCE_PASSED"

except Exception as error:
    result["status"] = "NORMALIZED_INFERENCE_DIAGNOSTIC_FAILED"
    result["error_type"] = type(error).__name__
    result["error_message"] = str(error)[:1200]
    result["traceback_tail"] = traceback.format_exc()[-1800:]

result["peak_process_rss_mib"] = round(
    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
)

print(
    "DAY37_REAL_NORMALIZED_INFERENCE_RESULT="
    + json.dumps(result),
    flush=True,
)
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
})

try:
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            child_code,
            str(ROOT),
            str(CHECKPOINT),
            str(BACKBONE),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    marker = "DAY37_REAL_NORMALIZED_INFERENCE_RESULT="

    lines = [
        line[len(marker):]
        for line in completed.stdout.splitlines()
        if line.startswith(marker)
    ]

    if completed.returncode == 0 and len(lines) == 1:
        result = json.loads(lines[0])
    else:
        result = {
            "status": "NORMALIZED_INFERENCE_SUBPROCESS_FAILED",
            "returncode": completed.returncode,
            "stderr_tail": completed.stderr[-1800:],
            "stdout_tail": completed.stdout[-700:],
        }

except subprocess.TimeoutExpired:
    result = {
        "status": "NORMALIZED_INFERENCE_SUBPROCESS_TIMEOUT",
        "timeout_seconds": 300,
    }

print("Inference status:", result["status"])
print("Stage:", result.get("stage", "unavailable"))

for field in (
    "checkpoint_payload_loaded",
    "strict_checkpoint_assignment",
    "serialized_preprocessor_restored",
    "serialized_postprocessor_restored",
    "cpu_preprocessing_executed",
    "input_allowlist_passed",
    "saved_state_normalization_verified",
    "predict_action_chunk_invoked",
    "raw_action_chunk_generated",
    "saved_action_postprocessing_executed",
    "action_postprocessing_formula_verified",
    "state_normalization_changes_observation",
    "raw_postprocessed_values_differ",
    "raw_postprocessed_max_abs_difference",
    "peak_process_rss_mib",
):
    if field in result:
        print(field + ":", result[field])

for name in ("raw_action", "postprocessed_action"):
    if name in result:
        print("\n" + name.upper())

        for field, value in result[name].items():
            print(" ", field + ":", value)

if result.get("error_message"):
    print("\nError:", result["error_message"])

if result.get("traceback_tail"):
    print("Traceback:", result["traceback_tail"])

if result.get("stderr_tail"):
    print("Subprocess stderr:", result["stderr_tail"])


section("3. SCIENTIFIC INTERPRETATION")

success = (
    result["status"] ==
    "REAL_CHECKPOINT_NORMALIZED_INFERENCE_PASSED"
)

print(
    "Real checkpoint-normalized SmolVLA inference:",
    "VERIFIED IN PILOT" if success else "NOT YET VERIFIED",
)

print(
    "Real policy action postprocessing:",
    "VERIFIED IN PILOT" if success else "NOT YET VERIFIED",
)

print("Correct LIBERO action units/calibration: UNVERIFIED")
print("Robot action execution: NOT PERFORMED")
print("LIBERO task success: NOT EVALUATED")
print("Original training-dataset provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global policy input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("4. SAVE EXPERIMENTAL EVIDENCE")

evidence = {
    "research_day": 37,
    "block": 3,
    "substep": "real_checkpoint_normalized_cpu_inference",
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "NORMALIZED_INFERENCE_PILOT_RECORDED",
    "runtime_result": result,
    "genuine_normalized_policy_inference_verified": success,
    "saved_processor_restoration_verified_in_pilot": (
        success
        and result.get("serialized_preprocessor_restored") is True
        and result.get("serialized_postprocessor_restored") is True
    ),
    "actual_policy_action_postprocessing_verified": (
        success
        and result.get("action_postprocessing_formula_verified")
        is True
    ),
    "robot_actions_executed": False,
    "libero_task_success_evaluated": False,
    "action_correctness_verified": False,
    "actual_libero_action_calibration_verified": False,
    "original_training_dataset_provenance_verified": False,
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

with (ROOT / OUTPUT).open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == expected_untracked | {"?? " + OUTPUT},
    "Unexpected repository changes after inference: "
    + repr(sorted(status())),
)

print("PASS: Block 3 normalized inference evidence saved")
print("PASS: prior experiments and checkpoint unchanged")
print("PASS: no simulator or robot action executed")
print("PASS: no optimizer or training performed")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")

section("DAY 37 BLOCK 3B EXPERIMENT COMPLETE")
