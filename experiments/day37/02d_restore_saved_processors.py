"""Day 37 Block 2D — restore serialized SmolVLA processors.

Directly load checkpoint-saved processor JSON manifests and
Safetensors statistics using LeRobot's from_pretrained API.

Compare restored processors against factory-constructed
processors using the same checkpoint-packaged statistics.

Offline CPU diagnostic. No policy checkpoint loading,
action generation, simulator execution, or training.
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

SCRIPT = "experiments/day37/02d_restore_saved_processors.py"
OUTPUT = "outputs/day37/02d_saved_processor_restoration.json"

PRIOR_FILES = {
    "experiments/day37/02_trace_normalization_statistics.py",
    "experiments/day37/02b_inspect_checkpoint_processor_assets.py",
    "experiments/day37/02c_test_checkpoint_statistics.py",
    "outputs/day37/02_normalization_statistics_trace.json",
    "outputs/day37/02b_checkpoint_processor_assets.json",
    "outputs/day37/02c_checkpoint_statistics_execution.json",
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
    require(
        path.is_file(),
        "Missing evidence: " + relative,
    )
    return json.loads(path.read_text(encoding="utf-8"))


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 37 BLOCK 2D — SAVED PROCESSOR RESTORATION")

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
    "Git repository not synchronized",
)

require(
    status() == {
        "?? " + item
        for item in PRIOR_FILES | {SCRIPT}
    },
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

previous = load_json(
    "outputs/day37/02c_checkpoint_statistics_execution.json"
)

assets = load_json(
    "outputs/day37/02b_checkpoint_processor_assets.json"
)

require(
    previous["status"] ==
    "CHECKPOINT_STATISTICS_EXECUTION_RECORDED",
    "Block 2C evidence not recorded",
)

require(
    previous["saved_statistics_factory_execution_verified"] is True,
    "Block 2C statistics execution did not pass",
)

require(
    assets["saved_processor_files_present"] is True,
    "Saved processor assets unavailable",
)

for record in (previous, assets):
    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer steps",
    )

    require(
        record["adapter_conditioning_authorized"] is False,
        "Adapter conditioning unexpectedly authorized",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Scientific gate unexpectedly promoted",
        )

print("PASS: Day 37 Block 1 baseline verified")
print("PASS: saved processor files previously inspected")
print("PASS: checkpoint-statistics factory test passed")
print("PASS: scientific restrictions preserved")


section("1. RESTORE SAVED PROCESSORS IN AN OFFLINE CPU SUBPROCESS")

child_code = r'''
import json
import inspect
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
    "preprocessor_restored": False,
    "postprocessor_restored": False,
    "saved_statistics_verified": False,
    "restored_preprocessing_executed": False,
    "restored_postprocessing_executed": False,
    "preprocessor_parity_verified": False,
    "postprocessor_parity_verified": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "robot_actions_executed": False,
    "optimizer_created": False,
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

    from lerobot.processor import DataProcessorPipeline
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

    result["installed_loader_signature"] = str(
        inspect.signature(DataProcessorPipeline.from_pretrained)
    )[:2000]

    # The saved pipeline targets CUDA and an online model ID.
    # Override only those environment-specific parameters.
    # Preserve saved normalization steps and statistics.
    pre_overrides = {
        "device_processor": {
            "device": "cpu",
        },
        "tokenizer_processor": {
            "tokenizer_name": str(backbone),
        },
    }

    post_overrides = {
        "device_processor": {
            "device": "cpu",
        },
    }

    result["override_scope"] = {
        "preprocessor": {
            "device": "cpu",
            "tokenizer_directory": str(backbone),
        },
        "postprocessor": {
            "device": "cpu",
        },
    }

    result["stage"] = "restore_saved_preprocessor"

    restored_pre = DataProcessorPipeline.from_pretrained(
        str(checkpoint),
        config_filename="policy_preprocessor.json",
        local_files_only=True,
        overrides=pre_overrides,
    )

    result["preprocessor_restored"] = True

    result["stage"] = "restore_saved_postprocessor"

    restored_post = DataProcessorPipeline.from_pretrained(
        str(checkpoint),
        config_filename="policy_postprocessor.json",
        local_files_only=True,
        overrides=post_overrides,
    )

    result["postprocessor_restored"] = True

    result["restored_preprocessor_stages"] = [
        type(step).__name__ for step in restored_pre.steps
    ]
    result["restored_postprocessor_stages"] = [
        type(step).__name__ for step in restored_post.steps
    ]

    expected_pre_stages = [
        "RenameObservationsProcessorStep",
        "AddBatchDimensionProcessorStep",
        "NewLineTaskProcessorStep",
        "TokenizerProcessorStep",
        "DeviceProcessorStep",
        "NormalizerProcessorStep",
    ]

    expected_post_stages = [
        "DeviceProcessorStep",
        "UnnormalizerProcessorStep",
    ]

    require(
        result["restored_preprocessor_stages"] ==
        expected_pre_stages,
        "Restored preprocessor stage order unexpected",
    )

    require(
        result["restored_postprocessor_stages"] ==
        expected_post_stages,
        "Restored postprocessor stage order unexpected",
    )

    result["stage"] = "verify_restored_statistics"

    saved = load_file(
        str(
            checkpoint /
            "policy_preprocessor_step_5_normalizer_processor.safetensors"
        ),
        device="cpu",
    )

    def verify_step_stats(pipeline, class_name):
        steps = [
            step for step in pipeline.steps
            if type(step).__name__ == class_name
        ]

        require(
            len(steps) == 1,
            "Expected one normalization step: " + class_name,
        )

        stats = getattr(steps[0], "stats", None)

        require(
            isinstance(stats, dict) and bool(stats),
            "Restored processor has no statistics: " + class_name,
        )

        checked = {}

        for feature in ("observation.state", "action"):
            require(
                feature in stats,
                "Restored statistics missing feature: " + feature,
            )

            checked[feature] = {}

            for quantity in ("mean", "std"):
                name = f"{feature}.{quantity}"

                require(
                    quantity in stats[feature],
                    "Missing restored statistic: " + name,
                )

                actual = stats[feature][quantity]
                reference = saved[name]

                require(
                    isinstance(actual, torch.Tensor),
                    "Restored statistic is not a tensor: " + name,
                )

                require(
                    list(actual.shape) == list(reference.shape),
                    "Restored statistic shape mismatch: " + name,
                )

                actual = actual.detach().cpu()

                require(
                    torch.equal(actual, reference),
                    "Restored statistic values differ: " + name,
                )

                checked[feature][quantity] = {
                    "shape": list(actual.shape),
                    "exact_match": True,
                }

        return checked

    result["restored_preprocessor_stats"] = verify_step_stats(
        restored_pre,
        "NormalizerProcessorStep",
    )

    result["restored_postprocessor_stats"] = verify_step_stats(
        restored_post,
        "UnnormalizerProcessorStep",
    )

    result["saved_statistics_verified"] = True

    result["stage"] = "construct_factory_comparison"

    config = SmolVLAConfig.from_pretrained(
        str(checkpoint)
    )
    config.device = "cpu"
    config.vlm_model_name = str(backbone)

    nested_stats = {
        "observation.state": {
            "mean": saved["observation.state.mean"],
            "std": saved["observation.state.std"],
        },
        "action": {
            "mean": saved["action.mean"],
            "std": saved["action.std"],
        },
    }

    factory_pre, factory_post = (
        make_smolvla_pre_post_processors(
            config,
            dataset_stats=nested_stats,
        )
    )

    result["factory_preprocessor_stages"] = [
        type(step).__name__ for step in factory_pre.steps
    ]
    result["factory_postprocessor_stages"] = [
        type(step).__name__ for step in factory_post.steps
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
        "Recorded observation continuity failed",
    )

    require(
        continuity["fresh_hdf5_tensor_continuity"] is True,
        "Fresh HDF5 continuity failed",
    )

    batch = {
        key: tensor.detach().cpu().squeeze(0)
        for key, tensor in bundle.observations.items()
    }

    batch["task"] = (
        "pick up the black bowl between the plate "
        "and the ramekin and place it on the plate"
    )

    result["stage"] = "compare_real_observation_preprocessing"

    with torch.inference_mode():
        actual = restored_pre(batch)
        expected = factory_pre(batch)

    result["restored_preprocessing_executed"] = True

    require(
        isinstance(actual, dict)
        and isinstance(expected, dict),
        "Preprocessor output is not a dictionary",
    )

    required = {
        "observation.images.image",
        "observation.images.image2",
        "observation.state",
        "observation.language.tokens",
        "observation.language.attention_mask",
    }

    require(
        required.issubset(actual)
        and required.issubset(expected),
        "Required prepared tensors missing",
    )

    tensor_comparisons = {}

    for key in sorted(required):
        left = actual[key]
        right = expected[key]

        require(
            isinstance(left, torch.Tensor)
            and isinstance(right, torch.Tensor),
            "Prepared value is not a tensor: " + key,
        )

        require(
            left.shape == right.shape
            and left.dtype == right.dtype,
            "Prepared tensor schema differs: " + key,
        )

        require(
            torch.equal(left, right),
            "Restored/factory outputs differ: " + key,
        )

        tensor_comparisons[key] = {
            "shape": list(left.shape),
            "dtype": str(left.dtype),
            "exact_values_equal": True,
        }

    require(
        list(actual["observation.state"].shape) == [1, 8],
        "Unexpected state tensor shape",
    )

    require(
        bool(torch.isfinite(
            actual["observation.state"]
        ).all()),
        "Restored state has nonfinite values",
    )

    result["preprocessor_tensor_comparisons"] = (
        tensor_comparisons
    )
    result["preprocessor_parity_verified"] = True

    result["stage"] = "compare_synthetic_action_postprocessing"

    synthetic = torch.linspace(
        -1.0,
        1.0,
        steps=350,
        dtype=torch.float32,
    ).reshape(1, 50, 7)

    with torch.inference_mode():
        actual_action = restored_post(
            synthetic.clone()
        )
        expected_action = factory_post(
            synthetic.clone()
        )

    result["restored_postprocessing_executed"] = True

    require(
        isinstance(actual_action, torch.Tensor)
        and isinstance(expected_action, torch.Tensor),
        "Postprocessor output not a tensor",
    )

    require(
        list(actual_action.shape) == [1, 50, 7],
        "Unexpected action output shape",
    )

    require(
        torch.equal(actual_action, expected_action),
        "Restored/factory action output mismatch",
    )

    require(
        bool(torch.isfinite(actual_action).all()),
        "Nonfinite restored action values",
    )

    expected_formula = (
        synthetic * saved["action.std"]
        + saved["action.mean"]
    )

    max_formula_error = float(
        (actual_action - expected_formula)
        .abs().max().item()
    )

    require(
        torch.allclose(
            actual_action,
            expected_formula,
            rtol=1e-5,
            atol=1e-5,
        ),
        "Saved action statistics formula mismatch",
    )

    result["action_postprocessing"] = {
        "input_shape": list(synthetic.shape),
        "output_shape": list(actual_action.shape),
        "restored_and_factory_outputs_exact": True,
        "formula": "action * saved_std + saved_mean",
        "max_abs_formula_difference": max_formula_error,
        "output_finite": True,
        "synthetic_action_input": True,
    }

    result["postprocessor_parity_verified"] = True

    result["status"] = (
        "SERIALIZED_PROCESSOR_RESTORATION_PASSED"
    )
    result["stage"] = "completed"

except Exception as error:
    result["status"] = (
        "SERIALIZED_PROCESSOR_RESTORATION_FAILED"
    )
    result["error_type"] = type(error).__name__
    result["error_message"] = str(error)[:1200]
    result["traceback_tail"] = traceback.format_exc()[-1200:]

print(
    "DAY37_RESTORED_RESULT=" + json.dumps(result),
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
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )

    marker = "DAY37_RESTORED_RESULT="

    lines = [
        line[len(marker):]
        for line in completed.stdout.splitlines()
        if line.startswith(marker)
    ]

    if completed.returncode == 0 and len(lines) == 1:
        result = json.loads(lines[0])
    else:
        result = {
            "status": "RESTORATION_SUBPROCESS_FAILED",
            "returncode": completed.returncode,
            "stdout_tail": completed.stdout[-600:],
            "stderr_tail": completed.stderr[-1600:],
        }

except subprocess.TimeoutExpired:
    result = {
        "status": "RESTORATION_SUBPROCESS_TIMEOUT",
        "timeout_seconds": 180,
    }

print("Restoration status:", result["status"])

for field in (
    "stage",
    "preprocessor_restored",
    "postprocessor_restored",
    "saved_statistics_verified",
    "restored_preprocessing_executed",
    "restored_postprocessing_executed",
    "preprocessor_parity_verified",
    "postprocessor_parity_verified",
):
    if field in result:
        print(field + ":", result[field])

if "restored_preprocessor_stages" in result:
    print(
        "Restored preprocessor stages:",
        result["restored_preprocessor_stages"],
    )

if "restored_postprocessor_stages" in result:
    print(
        "Restored postprocessor stages:",
        result["restored_postprocessor_stages"],
    )

for name, info in result.get(
    "preprocessor_tensor_comparisons", {}
).items():
    print(
        "TENSOR MATCH:",
        name,
        "| shape:", info["shape"],
        "| identical:", info["exact_values_equal"],
    )

if "action_postprocessing" in result:
    print(
        "Action postprocessing:",
        result["action_postprocessing"],
    )

if "error_message" in result:
    print("Error:", result["error_message"])

if "traceback_tail" in result:
    print("Error traceback:", result["traceback_tail"])

if "stderr_tail" in result:
    print("Subprocess stderr:", result["stderr_tail"])


section("2. RECORD SCIENTIFIC INTERPRETATION")

passed = (
    result["status"] ==
    "SERIALIZED_PROCESSOR_RESTORATION_PASSED"
)

print(
    "Checkpoint serialized processor restoration:",
    "PASSED" if passed else "NOT VERIFIED",
)

print(
    "Saved state/action statistics:",
    "VERIFIED IN RESTORED PIPELINE"
    if passed else "RESTORATION PENDING",
)

print(
    "Restored/factory numerical agreement:",
    "VERIFIED IN TEST" if passed else "NOT VERIFIED",
)

print("Original training dataset provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("LIBERO action units/calibration: UNVERIFIED")
print("Actual policy inference this step: NOT EXECUTED")
print("Robot task success: NOT EVALUATED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("3. SAVE RESEARCH EVIDENCE")

evidence = {
    "research_day": 37,
    "block": 2,
    "substep": "direct_serialized_processor_restoration",
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "SERIALIZED_PROCESSOR_RESTORATION_RECORDED",
    "runtime_result": result,
    "direct_processor_restoration_verified": passed,
    "checkpoint_statistics_restoration_verified": (
        passed and result.get("saved_statistics_verified") is True
    ),
    "restored_factory_preprocessing_parity_verified": (
        passed and result.get("preprocessor_parity_verified") is True
    ),
    "restored_factory_postprocessing_parity_verified": (
        passed and result.get("postprocessor_parity_verified") is True
    ),
    "only_cpu_and_tokenizer_path_overrides_requested": True,
    "original_training_dataset_provenance_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "libero_action_calibration_verified": False,
    "actual_model_weights_loaded_this_step": False,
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

require(
    status() == {
        "?? " + item
        for item in PRIOR_FILES | {SCRIPT, OUTPUT}
    },
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

print("PASS: serialized processor diagnostic evidence saved")
print("PASS: original checkpoint assets unchanged")
print("PASS: no pretrained policy weights loaded")
print("PASS: no policy inference or robot execution")
print("PASS: no training or optimizer activity")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")

section("DAY 37 BLOCK 2D DIAGNOSTIC COMPLETE")
