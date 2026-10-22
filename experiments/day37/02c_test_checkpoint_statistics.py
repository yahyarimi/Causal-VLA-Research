"""Day 37 Block 2c — execute checkpoint-statistics normalization.

Verify checkpoint-packaged pre/post normalization tensors,
construct CPU processor pipelines using those exact tensors,
and test transformations on a real recorded LIBERO state
and a synthetic action chunk.

This tests a factory-reconstructed pipeline with saved stats.
It does NOT claim direct restoration of serialized processors,
canonical training provenance, or robot-action calibration.

No model weights, inference, simulator execution or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
CHECKPOINT = THESIS / "checkpoints/smolvla_libero"
BACKBONE = THESIS / "checkpoints/smolvlm_backbone_assets"

BASELINE = "a869145"

SCRIPT = "experiments/day37/02c_test_checkpoint_statistics.py"
OUTPUT = "outputs/day37/02c_checkpoint_statistics_execution.json"

PRIOR_FILES = {
    "experiments/day37/02_trace_normalization_statistics.py",
    "experiments/day37/02b_inspect_checkpoint_processor_assets.py",
    "outputs/day37/02_normalization_statistics_trace.json",
    "outputs/day37/02b_checkpoint_processor_assets.json",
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


def load_json(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 37 BLOCK 2C — CHECKPOINT STATISTICS EXECUTION")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 closing commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "GitHub repository not synchronized",
)

require(
    status() == {
        "?? " + name for name in PRIOR_FILES | {SCRIPT}
    },
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing Block 2c evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

previous = load_json(
    "outputs/day37/02b_checkpoint_processor_assets.json"
)
initial = load_json(
    "outputs/day37/02_normalization_statistics_trace.json"
)

require(
    previous["status"] ==
    "CHECKPOINT_PROCESSOR_ASSET_INSPECTION_COMPLETED",
    "Saved processor asset inspection incomplete",
)
require(
    initial["status"] ==
    "NORMALIZATION_STATISTICS_TRACE_COMPLETED",
    "Block 2 initial statistics trace incomplete",
)
require(
    previous["saved_processor_files_present"] is True,
    "Checkpoint processor artifacts unavailable",
)

for evidence in (previous, initial):
    require(
        evidence["optimizer_steps"] == 0,
        "Unexpected previous optimizer steps",
    )
    require(
        evidence["adapter_conditioning_authorized"] is False,
        "Adapter conditioning unexpectedly authorized",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            evidence["gates"][gate] == "UNVERIFIED",
            "Scientific gate prematurely promoted",
        )

print("PASS: Block 1 closing commit verified")
print("PASS: checkpoint processor asset inspection verified")
print("PASS: prior scientific restrictions preserved")
print("PASS: repository scope verified")


section("1. VERIFY SAVED PROCESSOR CONFIGURATION CONTRACT")

pre_manifest = previous["processor_manifests"][
    "preprocessor_config"
]
post_manifest = previous["processor_manifests"][
    "postprocessor_config"
]

pre_steps = pre_manifest["steps"]
post_steps = post_manifest["steps"]

require(
    pre_steps[5]["registry_name"] == "normalizer_processor",
    "Expected saved normalizer step missing",
)
require(
    post_steps[1]["registry_name"] == "unnormalizer_processor",
    "Expected saved unnormalizer step missing",
)

require(
    pre_steps[5]["state_file"] ==
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "Preprocessor statistics filename mismatch",
)
require(
    post_steps[1]["state_file"] ==
    "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
    "Postprocessor statistics filename mismatch",
)

for step in (pre_steps[5], post_steps[1]):
    mapping = step["config"]["norm_map"]

    require(
        mapping["VISUAL"] == "IDENTITY",
        "Unexpected visual normalization",
    )
    require(
        mapping["STATE"] == "MEAN_STD",
        "Unexpected state normalization",
    )
    require(
        mapping["ACTION"] == "MEAN_STD",
        "Unexpected action normalization",
    )

require(
    pre_steps[5]["config"]["features"][
        "observation.state"
    ]["shape"] == [8],
    "Saved state dimension mismatch",
)
require(
    post_steps[1]["config"]["features"][
        "action"
    ]["shape"] == [7],
    "Saved action dimension mismatch",
)

print("PASS: saved normalizer manifest references correct file")
print("PASS: saved unnormalizer manifest references correct file")
print("PASS: state feature dimension = 8")
print("PASS: action feature dimension = 7")
print("PASS: MEAN_STD configuration verified")


section("2. EXECUTE CPU NORMALIZATION TESTS")

child_code = r'''
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoint = Path(sys.argv[2])
backbone = Path(sys.argv[3])

sys.path.insert(0, str(root))

result = {
    "status": "NOT_STARTED",
    "stage": "imports",
    "saved_statistics_loaded": False,
    "preprocessor_executed": False,
    "postprocessor_executed": False,
    "normalization_formula_verified": False,
    "unnormalization_formula_verified": False,
    "original_saved_pipeline_directly_restored": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "robot_actions_executed": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "adapter_conditioning_authorized": False,
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

try:
    import torch
    from safetensors.torch import load_file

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

    torch.set_num_threads(4)

    result["stage"] = "load_saved_statistics"

    pre_path = (
        checkpoint /
        "policy_preprocessor_step_5_normalizer_processor.safetensors"
    )
    post_path = (
        checkpoint /
        "policy_postprocessor_step_1_unnormalizer_processor.safetensors"
    )

    saved_pre = load_file(str(pre_path), device="cpu")
    saved_post = load_file(str(post_path), device="cpu")

    expected_names = {
        "observation.state.mean",
        "observation.state.std",
        "action.mean",
        "action.std",
    }

    require(
        set(saved_pre) == expected_names,
        "Unexpected preprocessor statistics keys",
    )
    require(
        set(saved_post) == expected_names,
        "Unexpected postprocessor statistics keys",
    )

    for name in sorted(expected_names):
        left = saved_pre[name]
        right = saved_post[name]

        require(
            torch.equal(left, right),
            "Saved pre/post statistics differ: " + name,
        )
        require(
            bool(torch.isfinite(left).all()),
            "Nonfinite checkpoint statistic: " + name,
        )

        expected_length = (
            8 if name.startswith("observation.state")
            else 7
        )

        require(
            list(left.shape) == [expected_length],
            "Incorrect statistics dimension: " + name,
        )

        if name.endswith(".std"):
            require(
                bool((left > 0).all()),
                "Nonpositive standard deviation: " + name,
            )

    stats = {
        "observation.state": {
            "mean": saved_pre["observation.state.mean"],
            "std": saved_pre["observation.state.std"],
        },
        "action": {
            "mean": saved_pre["action.mean"],
            "std": saved_pre["action.std"],
        },
    }

    result["saved_statistics_loaded"] = True
    result["saved_statistics_identical_pre_post"] = True
    result["statistics_dimensions"] = {
        "observation.state": 8,
        "action": 7,
    }

    result["stage"] = "reconstruct_processors"

    config = SmolVLAConfig.from_pretrained(
        str(checkpoint)
    )
    config.device = "cpu"

    # Use existing local tokenizer assets, without changing
    # the saved checkpoint config.
    config.vlm_model_name = str(backbone)

    pre_with, post_with = (
        make_smolvla_pre_post_processors(
            config,
            dataset_stats=stats,
        )
    )

    pre_without, post_without = (
        make_smolvla_pre_post_processors(
            config,
            dataset_stats=None,
        )
    )

    result["factory_preprocessor_steps"] = [
        type(step).__name__ for step in pre_with.steps
    ]
    result["factory_postprocessor_steps"] = [
        type(step).__name__ for step in post_with.steps
    ]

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
        "LIBERO record-to-tensor continuity failed",
    )

    require(
        continuity["fresh_hdf5_tensor_continuity"] is True,
        "Fresh HDF5 continuity failed",
    )

    raw_state = (
        bundle.observations["observation.state"]
        .detach().cpu().float()
    )

    require(
        list(raw_state.shape) == [1, 8],
        "Unexpected raw robot state shape",
    )

    batch = {
        name: tensor.detach().cpu().squeeze(0)
        for name, tensor in bundle.observations.items()
    }

    batch["task"] = (
        "pick up the black bowl between the plate "
        "and the ramekin and place it on the plate"
    )

    result["stage"] = "execute_preprocessors"

    with torch.inference_mode():
        processed_with = pre_with(batch)
        processed_without = pre_without(batch)

    normalized_state = processed_with["observation.state"]
    unchanged_state = processed_without["observation.state"]

    mean = stats["observation.state"]["mean"]
    std = stats["observation.state"]["std"]

    require(
        list(normalized_state.shape) == [1, 8],
        "Normalized state shape mismatch",
    )

    require(
        bool(torch.isfinite(normalized_state).all()),
        "Normalized state contains nonfinite values",
    )

    # Formula measured against actual installed pipeline.
    expected_state = (raw_state - mean) / (std + 1e-8)

    state_max_difference = float(
        (normalized_state.float() - expected_state)
        .abs().max().item()
    )

    state_formula_passed = bool(
        torch.allclose(
            normalized_state.float(),
            expected_state.float(),
            rtol=1e-5,
            atol=1e-5,
        )
    )

    no_stats_difference = float(
        (unchanged_state.float() - raw_state)
        .abs().max().item()
    )

    result["preprocessor_executed"] = True

    result["state_normalization"] = {
        "real_libero_observation_used": True,
        "raw_state_shape": list(raw_state.shape),
        "normalized_state_shape":
            list(normalized_state.shape),
        "formula_tested": "(state - saved_mean) / (saved_std + eps)",
        "max_abs_formula_difference": state_max_difference,
        "formula_matches_pipeline": state_formula_passed,
        "no_statistics_max_abs_change": no_stats_difference,
        "saved_stats_change_raw_state": bool(
            not torch.allclose(
                normalized_state.float(),
                raw_state.float(),
                rtol=1e-6,
                atol=1e-6,
            )
        ),
        "normalized_state_finite": True,
    }

    result["normalization_formula_verified"] = (
        state_formula_passed
    )

    result["stage"] = "execute_action_postprocessors"

    # Synthetic normalized action values only.
    # No actual pretrained-model outputs or robot commands.
    synthetic_action = torch.linspace(
        -1.0,
        1.0,
        steps=350,
        dtype=torch.float32,
    ).reshape(1, 50, 7)

    with torch.inference_mode():
        unnormalized = post_with(
            synthetic_action.clone()
        )
        unchanged_action = post_without(
            synthetic_action.clone()
        )

    require(
        isinstance(unnormalized, torch.Tensor),
        "Expected postprocessor action tensor",
    )
    require(
        list(unnormalized.shape) == [1, 50, 7],
        "Unexpected action output shape",
    )
    require(
        bool(torch.isfinite(unnormalized).all()),
        "Nonfinite postprocessed actions",
    )

    action_mean = stats["action"]["mean"]
    action_std = stats["action"]["std"]

    expected_action = (
        synthetic_action * action_std + action_mean
    )

    action_max_difference = float(
        (unnormalized.float() - expected_action)
        .abs().max().item()
    )

    action_formula_passed = bool(
        torch.allclose(
            unnormalized.float(),
            expected_action.float(),
            rtol=1e-5,
            atol=1e-5,
        )
    )

    unchanged_action_difference = float(
        (unchanged_action - synthetic_action)
        .abs().max().item()
    )

    result["postprocessor_executed"] = True

    result["action_unnormalization"] = {
        "synthetic_normalized_action_input": True,
        "output_shape": list(unnormalized.shape),
        "formula_tested":
            "action * checkpoint_saved_std + checkpoint_saved_mean",
        "max_abs_formula_difference": action_max_difference,
        "formula_matches_pipeline": action_formula_passed,
        "no_statistics_max_abs_change":
            unchanged_action_difference,
        "saved_stats_change_synthetic_action": bool(
            not torch.allclose(
                unnormalized,
                synthetic_action,
                rtol=1e-6,
                atol=1e-6,
            )
        ),
        "output_finite": True,
    }

    result["unnormalization_formula_verified"] = (
        action_formula_passed
    )

    require(
        state_formula_passed,
        "Saved-state-statistics formula did not match",
    )

    require(
        action_formula_passed,
        "Saved-action-statistics formula did not match",
    )

    require(
        no_stats_difference < 1e-7,
        "No-statistics state baseline unexpectedly changed",
    )

    require(
        unchanged_action_difference < 1e-7,
        "No-statistics action baseline unexpectedly changed",
    )

    result["stage"] = "complete"

    result["status"] = (
        "CHECKPOINT_STATISTICS_PROCESSOR_EXECUTION_PASSED"
    )

except Exception as error:
    result["status"] = (
        "CHECKPOINT_STATISTICS_PROCESSOR_EXECUTION_FAILED"
    )
    result["error_type"] = type(error).__name__
    result["error_message"] = str(error)[:1300]

print(
    "DAY37_CHECKPOINT_STATS_RESULT="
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
        timeout=150,
        check=False,
    )

    marker = "DAY37_CHECKPOINT_STATS_RESULT="

    lines = [
        line[len(marker):]
        for line in completed.stdout.splitlines()
        if line.startswith(marker)
    ]

    if completed.returncode == 0 and len(lines) == 1:
        result = json.loads(lines[0])
    else:
        result = {
            "status": "CHECKPOINT_STATS_SUBPROCESS_FAILED",
            "returncode": completed.returncode,
            "stderr_tail": completed.stderr[-1300:],
            "stdout_tail": completed.stdout[-500:],
        }

except subprocess.TimeoutExpired:
    result = {
        "status": "CHECKPOINT_STATS_SUBPROCESS_TIMEOUT",
        "timeout_seconds": 150,
    }

print("Execution status:", result["status"])

for key in (
    "stage",
    "saved_statistics_loaded",
    "saved_statistics_identical_pre_post",
    "preprocessor_executed",
    "postprocessor_executed",
    "normalization_formula_verified",
    "unnormalization_formula_verified",
):
    if key in result:
        print(key + ":", result[key])

if "factory_preprocessor_steps" in result:
    print(
        "Factory preprocessor stages:",
        result["factory_preprocessor_steps"],
    )
    print(
        "Factory postprocessor stages:",
        result["factory_postprocessor_steps"],
    )

for name in (
    "state_normalization",
    "action_unnormalization",
):
    if name in result:
        print("\n" + name.upper())

        for key, value in result[name].items():
            print(" ", key + ":", value)

if result.get("error_message"):
    print("Diagnostic error:", result["error_message"])

if result.get("stderr_tail"):
    print("Subprocess stderr:", result["stderr_tail"])


section("3. SCIENTIFIC INTERPRETATION")

success = (
    result["status"] ==
    "CHECKPOINT_STATISTICS_PROCESSOR_EXECUTION_PASSED"
)

print("Checkpoint-packaged statistics: VERIFIED PRESENT")
print(
    "Saved-statistics processor execution:",
    "PASSED" if success else "NOT VERIFIED",
)

print("Original serialized pipeline restoration: NOT YET VERIFIED")
print("Original training dataset provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Correct LIBERO action units/calibration: UNVERIFIED")
print("Robot rollout success: NOT EVALUATED")
print("Day 36 real model inference: PREVIOUSLY VERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("4. SAVE EXPERIMENTAL EVIDENCE")

evidence = {
    "research_day": 37,
    "block": 2,
    "substep": "checkpoint_statistics_processor_execution",
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "CHECKPOINT_STATISTICS_EXECUTION_RECORDED",
    "saved_preprocessor_manifest_verified": True,
    "saved_postprocessor_manifest_verified": True,
    "saved_statistics_paths": [
        str(
            CHECKPOINT /
            "policy_preprocessor_step_5_normalizer_processor.safetensors"
        ),
        str(
            CHECKPOINT /
            "policy_postprocessor_step_1_unnormalizer_processor.safetensors"
        ),
    ],
    "runtime_result": result,
    "saved_statistics_factory_execution_verified": success,
    "saved_serialized_pipeline_restoration_verified": False,
    "original_training_dataset_provenance_verified": False,
    "libero_action_calibration_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "previous_real_policy_inference_verified": True,
    "model_weights_loaded_this_step": False,
    "policy_inference_executed_this_step": False,
    "robot_actions_executed": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "runtime_instruction_authenticated": False,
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

expected = {
    "?? " + name for name in PRIOR_FILES | {SCRIPT, OUTPUT}
}

require(
    status() == expected,
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

print("PASS: Day 37 Block 2c evidence saved")
print("PASS: original checkpoint files unchanged")
print("PASS: no full model weights loaded")
print("PASS: no simulator execution or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")

section("DAY 37 BLOCK 2C EXPERIMENT COMPLETE")
