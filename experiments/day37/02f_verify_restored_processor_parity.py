"""Day 37 Block 2F — corrected serialized-processor parity test.

Restore saved LeRobot processors from the checkpoint.
Respect NumPy ndarray statistics as legitimate restored state.
Compare restored and factory-reconstructed processor outputs.

No policy model weights, inference, simulator actions, or training.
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

BASELINE = "a869145"

SCRIPT = "experiments/day37/02f_verify_restored_processor_parity.py"
OUTPUT = "outputs/day37/02f_restored_processor_parity.json"

PREVIOUS = {
    "experiments/day37/02_trace_normalization_statistics.py",
    "experiments/day37/02b_inspect_checkpoint_processor_assets.py",
    "experiments/day37/02c_test_checkpoint_statistics.py",
    "experiments/day37/02d_restore_saved_processors.py",
    "experiments/day37/02e_diagnose_restored_stats.py",
    "outputs/day37/02_normalization_statistics_trace.json",
    "outputs/day37/02b_checkpoint_processor_assets.json",
    "outputs/day37/02c_checkpoint_statistics_execution.json",
    "outputs/day37/02d_saved_processor_restoration.json",
    "outputs/day37/02e_restored_stats_diagnostic.json",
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
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def read_json(path):
    return json.loads(
        (ROOT / path).read_text(encoding="utf-8")
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 37 BLOCK 2F — CORRECTED PROCESSOR PARITY")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Git commit",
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
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite parity evidence",
)
require(
    status() == {"?? " + name for name in PREVIOUS | {SCRIPT}},
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

earlier = read_json(
    "outputs/day37/02e_restored_stats_diagnostic.json"
)

previous = read_json(
    "outputs/day37/02c_checkpoint_statistics_execution.json"
)

require(
    earlier["runtime_result"]["status"] ==
    "RESTORED_STATISTICS_TYPE_DIAGNOSTIC_COMPLETED",
    "Earlier type diagnostic incomplete",
)
require(
    earlier["runtime_result"][
        "all_restored_statistics_match_saved_values"
    ] is True,
    "Restored statistics did not match saved checkpoint values",
)
require(
    previous["saved_statistics_factory_execution_verified"] is True,
    "Factory processor with checkpoint statistics not verified",
)

for record in (earlier, previous):
    require(
        record["optimizer_steps"] == 0,
        "Unexpected prior optimizer steps",
    )
    require(
        record["adapter_conditioning_authorized"] is False,
        "Adapter conditioning unexpectedly authorized",
    )
    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate unexpectedly promoted",
        )

print("PASS: prior restoration type diagnostic verified")
print("PASS: all restored NumPy statistics match saved tensors")
print("PASS: factory checkpoint-statistics test verified")
print("PASS: prior scientific restrictions preserved")


section("1. RUN OFFLINE RESTORED/FACTORY PARITY EXPERIMENT")

child_code = r'''
import json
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
    "serialized_preprocessor_restored": False,
    "serialized_postprocessor_restored": False,
    "restored_statistics_exactly_match_checkpoint": False,
    "restored_preprocessor_executed": False,
    "restored_postprocessor_executed": False,
    "input_tensor_parity_verified": False,
    "action_postprocessing_parity_verified": False,
    "checkpoint_model_weights_loaded": False,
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

    result["stage"] = "restore_serialized_processors"

    restored_pre = DataProcessorPipeline.from_pretrained(
        str(checkpoint),
        config_filename="policy_preprocessor.json",
        local_files_only=True,
        overrides={
            "device_processor": {"device": "cpu"},
            "tokenizer_processor": {
                "tokenizer_name": str(backbone)
            },
        },
    )

    result["serialized_preprocessor_restored"] = True

    restored_post = DataProcessorPipeline.from_pretrained(
        str(checkpoint),
        config_filename="policy_postprocessor.json",
        local_files_only=True,
        overrides={
            "device_processor": {"device": "cpu"},
        },
    )

    result["serialized_postprocessor_restored"] = True

    result["restored_preprocessor_stages"] = [
        type(step).__name__ for step in restored_pre.steps
    ]
    result["restored_postprocessor_stages"] = [
        type(step).__name__ for step in restored_post.steps
    ]

    require(
        result["restored_preprocessor_stages"] == [
            "RenameObservationsProcessorStep",
            "AddBatchDimensionProcessorStep",
            "NewLineTaskProcessorStep",
            "TokenizerProcessorStep",
            "DeviceProcessorStep",
            "NormalizerProcessorStep",
        ],
        "Unexpected restored preprocessor stages",
    )

    require(
        result["restored_postprocessor_stages"] == [
            "DeviceProcessorStep",
            "UnnormalizerProcessorStep",
        ],
        "Unexpected restored postprocessor stages",
    )

    result["stage"] = "verify_restored_statistics"

    saved = load_file(
        str(
            checkpoint /
            "policy_preprocessor_step_5_normalizer_processor.safetensors"
        ),
        device="cpu",
    )

    require(
        set(saved) == {
            "observation.state.mean",
            "observation.state.std",
            "action.mean",
            "action.std",
        },
        "Unexpected saved normalization tensors",
    )

    def verify_stats(pipeline, class_name):
        found = [
            step for step in pipeline.steps
            if type(step).__name__ == class_name
        ]

        require(
            len(found) == 1,
            "Missing restored normalization step",
        )

        stats = found[0].stats

        require(
            isinstance(stats, dict),
            "Restored statistics container is not a dictionary",
        )

        verified = {}

        for key, reference in saved.items():
            feature, statistic = key.rsplit(".", 1)

            require(
                feature in stats and statistic in stats[feature],
                "Missing restored statistic: " + key,
            )

            original = stats[feature][statistic]

            # The restored API returns NumPy ndarrays.
            # Conversion to a separate CPU tensor is used
            # for verification, not to mutate the pipeline.
            actual = torch.as_tensor(
                original,
                dtype=torch.float32,
                device="cpu",
            )

            require(
                actual.shape == reference.shape,
                "Restored statistic shape mismatch: " + key,
            )

            require(
                torch.equal(actual, reference),
                "Restored statistic value mismatch: " + key,
            )

            require(
                bool(torch.isfinite(actual).all()),
                "Restored statistic nonfinite: " + key,
            )

            if statistic == "std":
                require(
                    bool((actual > 0).all()),
                    "Restored std is nonpositive: " + key,
                )

            verified[key] = {
                "python_type": type(original).__name__,
                "shape": list(actual.shape),
                "exact_checkpoint_match": True,
            }

        return verified

    result["preprocessor_saved_statistics"] = verify_stats(
        restored_pre,
        "NormalizerProcessorStep",
    )

    result["postprocessor_saved_statistics"] = verify_stats(
        restored_post,
        "UnnormalizerProcessorStep",
    )

    result["restored_statistics_exactly_match_checkpoint"] = True

    result["stage"] = "construct_factory_processors"

    config = SmolVLAConfig.from_pretrained(str(checkpoint))
    config.device = "cpu"
    config.vlm_model_name = str(backbone)

    statistics = {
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
            dataset_stats=statistics,
        )
    )

    result["factory_preprocessor_stages"] = [
        type(step).__name__ for step in factory_pre.steps
    ]

    result["factory_postprocessor_stages"] = [
        type(step).__name__ for step in factory_post.steps
    ]

    result["stage"] = "prepare_recorded_libero_input"

    source_path = (
        root / "outputs/day31/01_instruction_acquisition_audit.json"
    )

    source = json.loads(
        source_path.read_text(encoding="utf-8")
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
        "Recorded LIBERO input continuity failed",
    )

    require(
        continuity["fresh_hdf5_tensor_continuity"] is True,
        "Fresh LIBERO HDF5 continuity failed",
    )

    input_sample = {
        name: tensor.detach().cpu().squeeze(0)
        for name, tensor in bundle.observations.items()
    }

    input_sample["task"] = (
        "pick up the black bowl between the plate "
        "and the ramekin and place it on the plate"
    )

    result["stage"] = "execute_restored_preprocessor"

    with torch.inference_mode():
        restored_input = restored_pre(input_sample)

    result["restored_preprocessor_executed"] = True

    result["stage"] = "execute_factory_preprocessor"

    with torch.inference_mode():
        factory_input = factory_pre(input_sample)

    required = {
        "observation.images.image",
        "observation.images.image2",
        "observation.state",
        "observation.language.tokens",
        "observation.language.attention_mask",
    }

    comparisons = {}

    for name in sorted(required):
        left = restored_input[name]
        right = factory_input[name]

        require(
            isinstance(left, torch.Tensor)
            and isinstance(right, torch.Tensor),
            "Expected tensor for: " + name,
        )

        require(
            left.shape == right.shape,
            "Processor output shape mismatch: " + name,
        )

        require(
            left.dtype == right.dtype,
            "Processor output dtype mismatch: " + name,
        )

        exact = bool(torch.equal(left, right))

        if left.dtype.is_floating_point:
            max_difference = float(
                (left.float() - right.float()).abs().max()
            )
        else:
            max_difference = (
                0.0 if exact else None
            )

        comparisons[name] = {
            "shape": list(left.shape),
            "dtype": str(left.dtype),
            "exactly_equal": exact,
            "max_abs_difference": max_difference,
        }

    result["preprocessor_tensor_comparisons"] = comparisons

    result["input_tensor_parity_verified"] = all(
        item["exactly_equal"]
        for item in comparisons.values()
    )

    result["stage"] = "execute_restored_action_postprocessor"

    # Diagnostic synthetic tensor, not a model prediction.
    synthetic_action = torch.linspace(
        -1.0,
        1.0,
        steps=350,
        dtype=torch.float32,
    ).reshape(1, 50, 7)

    with torch.inference_mode():
        restored_actions = restored_post(
            synthetic_action.clone()
        )

    result["restored_postprocessor_executed"] = True

    result["stage"] = "execute_factory_action_postprocessor"

    with torch.inference_mode():
        factory_actions = factory_post(
            synthetic_action.clone()
        )

    require(
        isinstance(restored_actions, torch.Tensor),
        "Restored action output is not a tensor",
    )

    require(
        isinstance(factory_actions, torch.Tensor),
        "Factory action output is not a tensor",
    )

    require(
        list(restored_actions.shape) == [1, 50, 7],
        "Unexpected restored action output shape",
    )

    finite = bool(torch.isfinite(restored_actions).all())

    exact_action_parity = bool(
        torch.equal(restored_actions, factory_actions)
    )

    max_output_difference = float(
        (restored_actions.float() - factory_actions.float())
        .abs().max()
    )

    expected_formula = (
        synthetic_action * saved["action.std"]
        + saved["action.mean"]
    )

    max_formula_difference = float(
        (restored_actions.float() - expected_formula.float())
        .abs().max()
    )

    result["action_postprocessor_comparison"] = {
        "shape": list(restored_actions.shape),
        "dtype": str(restored_actions.dtype),
        "finite": finite,
        "restored_factory_exactly_equal": exact_action_parity,
        "max_abs_restored_factory_difference":
            max_output_difference,
        "max_abs_saved_stats_formula_difference":
            max_formula_difference,
        "formula_allclose": bool(
            torch.allclose(
                restored_actions.float(),
                expected_formula.float(),
                rtol=1e-5,
                atol=1e-5,
            )
        ),
        "synthetic_input": True,
    }

    result["action_postprocessing_parity_verified"] = (
        exact_action_parity and finite
    )

    require(
        result["action_postprocessor_comparison"][
            "formula_allclose"
        ],
        "Restored postprocessor formula differs",
    )

    require(
        result["input_tensor_parity_verified"],
        "Restored and factory input tensors differ",
    )

    require(
        result["action_postprocessing_parity_verified"],
        "Restored and factory action outputs differ",
    )

    result["status"] = (
        "RESTORED_PROCESSOR_NUMERICAL_PARITY_PASSED"
    )
    result["stage"] = "completed"

except Exception as error:
    result["status"] = (
        "RESTORED_PROCESSOR_NUMERICAL_PARITY_FAILED"
    )
    result["error_type"] = type(error).__name__
    result["error_message"] = str(error)[:1000]
    result["traceback_tail"] = traceback.format_exc()[-1400:]

print(
    "DAY37_PROCESSOR_PARITY_RESULT="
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
        timeout=180,
        check=False,
    )

    marker = "DAY37_PROCESSOR_PARITY_RESULT="

    lines = [
        line[len(marker):]
        for line in completed.stdout.splitlines()
        if line.startswith(marker)
    ]

    if completed.returncode == 0 and len(lines) == 1:
        result = json.loads(lines[0])
    else:
        result = {
            "status": "PROCESSOR_PARITY_SUBPROCESS_FAILED",
            "returncode": completed.returncode,
            "stdout_tail": completed.stdout[-600:],
            "stderr_tail": completed.stderr[-1400:],
        }

except subprocess.TimeoutExpired:
    result = {
        "status": "PROCESSOR_PARITY_SUBPROCESS_TIMEOUT",
        "timeout_seconds": 180,
    }

print("Experiment status:", result["status"])

for field in (
    "stage",
    "serialized_preprocessor_restored",
    "serialized_postprocessor_restored",
    "restored_statistics_exactly_match_checkpoint",
    "restored_preprocessor_executed",
    "restored_postprocessor_executed",
    "input_tensor_parity_verified",
    "action_postprocessing_parity_verified",
):
    if field in result:
        print(field + ":", result[field])

print("\nPREPROCESSOR TENSOR COMPARISONS")

for name, details in result.get(
    "preprocessor_tensor_comparisons", {}
).items():
    print(
        name,
        "| shape:", details["shape"],
        "| dtype:", details["dtype"],
        "| exact parity:", details["exactly_equal"],
        "| max diff:", details["max_abs_difference"],
    )

if "action_postprocessor_comparison" in result:
    print("\nACTION POSTPROCESSOR")

    for key, value in result[
        "action_postprocessor_comparison"
    ].items():
        print(key + ":", value)

if result.get("error_message"):
    print("\nDiagnostic error:", result["error_message"])

if result.get("traceback_tail"):
    print("Traceback:", result["traceback_tail"])

if result.get("stderr_tail"):
    print("Subprocess stderr:", result["stderr_tail"])


section("2. SCIENTIFIC INTERPRETATION")

passed = (
    result["status"] ==
    "RESTORED_PROCESSOR_NUMERICAL_PARITY_PASSED"
)

print(
    "Restored processor numerical parity:",
    "VERIFIED IN TEST" if passed else "NOT YET VERIFIED",
)

print("Checkpoint statistics provenance: CHECKPOINT-PACKAGED")
print("Original training dataset provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("LIBERO action calibration: UNVERIFIED")
print("Live LIBERO rollout: NOT EXECUTED")
print("Actual model inference this block: NOT EXECUTED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global policy input enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("3. SAVE DIAGNOSTIC EVIDENCE")

evidence = {
    "research_day": 37,
    "block": 2,
    "substep": "corrected_serialized_processor_parity",
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "RESTORED_PROCESSOR_PARITY_DIAGNOSTIC_RECORDED",
    "runtime_result": result,
    "checkpoint_saved_statistics_restoration_verified": (
        result.get(
            "restored_statistics_exactly_match_checkpoint"
        ) is True
    ),
    "restored_factory_input_parity_verified": (
        result.get("input_tensor_parity_verified") is True
    ),
    "restored_factory_action_parity_verified": (
        result.get(
            "action_postprocessing_parity_verified"
        ) is True
    ),
    "overall_restoration_parity_verified": passed,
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
        "?? " + name for name in PREVIOUS | {SCRIPT, OUTPUT}
    },
    "Unexpected repository changes: "
    + repr(sorted(status())),
)

print("PASS: numerical parity evidence saved")
print("PASS: original checkpoint and source unchanged")
print("PASS: no pretrained-model forward pass")
print("PASS: no simulator or hardware action executed")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")

section("DAY 37 BLOCK 2F EXPERIMENT COMPLETE")
