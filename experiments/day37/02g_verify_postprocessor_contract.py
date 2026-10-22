"""Day 37 Block 2G: verify restored action postprocessor contract.

Use an action-containing dictionary for the serialized pipeline,
and a tensor for the factory pipeline. Compare their outputs and
the formula defined by checkpoint-packaged action statistics.

No model weights, inference, LIBERO rollout, or training.
"""

from pathlib import Path
from datetime import datetime
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT.parent / "checkpoints/smolvla_libero"
BACKBONE = ROOT.parent / "checkpoints/smolvlm_backbone_assets"

SCRIPT = "experiments/day37/02g_verify_postprocessor_contract.py"
OUTPUT = "outputs/day37/02g_postprocessor_contract.json"

PREVIOUS = {
    "experiments/day37/02_trace_normalization_statistics.py",
    "experiments/day37/02b_inspect_checkpoint_processor_assets.py",
    "experiments/day37/02c_test_checkpoint_statistics.py",
    "experiments/day37/02d_restore_saved_processors.py",
    "experiments/day37/02e_diagnose_restored_stats.py",
    "experiments/day37/02f_verify_restored_processor_parity.py",
    "outputs/day37/02_normalization_statistics_trace.json",
    "outputs/day37/02b_checkpoint_processor_assets.json",
    "outputs/day37/02c_checkpoint_statistics_execution.json",
    "outputs/day37/02d_saved_processor_restoration.json",
    "outputs/day37/02e_restored_stats_diagnostic.json",
    "outputs/day37/02f_restored_processor_parity.json",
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
            cwd=ROOT, text=True
        ).splitlines()
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 37 BLOCK 2G — POSTPROCESSOR INPUT CONTRACT")

require(
    git("rev-parse", "--short", "HEAD") == "a869145",
    "Unexpected Git baseline",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Repository not synchronized",
)
require(
    status() == {"?? " + x for x in PREVIOUS | {SCRIPT}},
    "Unexpected repository modifications: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

previous = json.loads(
    (
        ROOT / "outputs/day37/02f_restored_processor_parity.json"
    ).read_text(encoding="utf-8")
)

diagnostic = previous["runtime_result"]

require(
    diagnostic["status"] ==
    "RESTORED_PROCESSOR_NUMERICAL_PARITY_FAILED",
    "Expected earlier failed diagnostic",
)
require(
    diagnostic["input_tensor_parity_verified"] is True,
    "Earlier five-tensor input parity not verified",
)
require(
    diagnostic["restored_statistics_exactly_match_checkpoint"] is True,
    "Earlier saved statistics comparison incomplete",
)
require(
    diagnostic["stage"] == "execute_restored_action_postprocessor",
    "Previous experiment failed at unexpected stage",
)
require(
    "EnvTransition must be a dictionary" in
    diagnostic["error_message"],
    "Previous failure is not the expected input-contract error",
)
require(
    previous["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)
require(
    previous["adapter_conditioning_authorized"] is False,
    "Unexpected adapter authorization",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: previous saved statistics verification")
print("PASS: all five preprocessor tensor outputs matched exactly")
print("PASS: dictionary-input mismatch identified")
print("PASS: previous failed experiment preserved")


section("1. TEST SAVED ACTION POSTPROCESSOR")

child_code = r'''
import json
import sys
import traceback
from pathlib import Path

checkpoint = Path(sys.argv[1])
backbone = Path(sys.argv[2])

result = {
    "status": "NOT_STARTED",
    "stage": "imports",
    "serialized_postprocessor_restored": False,
    "saved_action_statistics_verified": False,
    "dictionary_action_input_accepted": False,
    "restored_postprocessing_executed": False,
    "factory_postprocessing_executed": False,
    "action_parity_verified": False,
    "formula_verified": False,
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

    torch.set_num_threads(4)

    result["stage"] = "restore_saved_postprocessor"

    restored = DataProcessorPipeline.from_pretrained(
        str(checkpoint),
        config_filename="policy_postprocessor.json",
        local_files_only=True,
        overrides={
            "device_processor": {"device": "cpu"},
        },
    )

    result["serialized_postprocessor_restored"] = True

    result["restored_stages"] = [
        type(step).__name__ for step in restored.steps
    ]

    require(
        result["restored_stages"] == [
            "DeviceProcessorStep",
            "UnnormalizerProcessorStep",
        ],
        "Unexpected saved postprocessor stages",
    )

    result["stage"] = "validate_saved_statistics"

    saved = load_file(
        str(
            checkpoint /
            "policy_postprocessor_step_1_unnormalizer_processor.safetensors"
        ),
        device="cpu",
    )

    step = restored.steps[1]
    stats = step.stats

    for feature in ("observation.state", "action"):
        for quantity in ("mean", "std"):
            key = f"{feature}.{quantity}"

            actual = torch.as_tensor(
                stats[feature][quantity],
                dtype=torch.float32,
                device="cpu",
            )

            require(
                torch.equal(actual, saved[key]),
                "Restored statistic mismatch: " + key,
            )

    result["saved_action_statistics_verified"] = True

    result["stage"] = "construct_factory_comparator"

    config = SmolVLAConfig.from_pretrained(str(checkpoint))
    config.device = "cpu"
    config.vlm_model_name = str(backbone)

    stats_for_factory = {
        "observation.state": {
            "mean": saved["observation.state.mean"],
            "std": saved["observation.state.std"],
        },
        "action": {
            "mean": saved["action.mean"],
            "std": saved["action.std"],
        },
    }

    _, factory_post = make_smolvla_pre_post_processors(
        config,
        dataset_stats=stats_for_factory,
    )

    result["factory_stages"] = [
        type(step).__name__ for step in factory_post.steps
    ]

    result["stage"] = "run_serialized_postprocessor"

    # Artificial normalized action, NOT a model prediction.
    synthetic = torch.linspace(
        -1.0, 1.0, steps=350, dtype=torch.float32
    ).reshape(1, 50, 7)

    # The restored pipeline uses the EnvTransition dictionary
    # interface. The factory postprocessor uses PolicyAction.
    restored_input = {"action": synthetic.clone()}

    with torch.inference_mode():
        restored_output = restored(restored_input)

    result["dictionary_action_input_accepted"] = True
    result["restored_postprocessing_executed"] = True

    result["restored_output_type"] = type(restored_output).__name__

    if isinstance(restored_output, dict):
        result["restored_output_keys"] = sorted(
            str(key) for key in restored_output
        )
        require(
            "action" in restored_output,
            "Restored output dictionary lacks action",
        )
        restored_actions = restored_output["action"]

    elif isinstance(restored_output, torch.Tensor):
        restored_actions = restored_output

    else:
        raise TypeError(
            "Unexpected restored output type: " +
            type(restored_output).__name__
        )

    require(
        isinstance(restored_actions, torch.Tensor),
        "Restored action is not a tensor",
    )

    result["stage"] = "run_factory_postprocessor"

    with torch.inference_mode():
        factory_actions = factory_post(synthetic.clone())

    result["factory_postprocessing_executed"] = True

    require(
        isinstance(factory_actions, torch.Tensor),
        "Factory output is not a tensor",
    )

    require(
        list(restored_actions.shape) == [1, 50, 7],
        "Unexpected restored action shape",
    )

    require(
        restored_actions.shape == factory_actions.shape,
        "Restored/factory action shapes differ",
    )

    require(
        restored_actions.dtype == factory_actions.dtype,
        "Restored/factory action dtypes differ",
    )

    require(
        bool(torch.isfinite(restored_actions).all()),
        "Restored actions contain nonfinite values",
    )

    max_parity_difference = float(
        (restored_actions - factory_actions)
        .abs().max().item()
    )

    exact_parity = bool(
        torch.equal(restored_actions, factory_actions)
    )

    formula_output = (
        synthetic * saved["action.std"]
        + saved["action.mean"]
    )

    max_formula_difference = float(
        (restored_actions - formula_output)
        .abs().max().item()
    )

    formula_matches = bool(
        torch.allclose(
            restored_actions,
            formula_output,
            rtol=1e-5,
            atol=1e-5,
        )
    )

    result["action_comparison"] = {
        "input_shape": list(synthetic.shape),
        "output_shape": list(restored_actions.shape),
        "output_dtype": str(restored_actions.dtype),
        "restored_factory_exact": exact_parity,
        "max_abs_parity_difference": max_parity_difference,
        "checkpoint_formula_matches": formula_matches,
        "max_abs_formula_difference": max_formula_difference,
        "synthetic_action_input": True,
    }

    result["action_parity_verified"] = exact_parity
    result["formula_verified"] = formula_matches

    require(
        exact_parity,
        "Restored and factory actions differ",
    )

    require(
        formula_matches,
        "Checkpoint-statistics formula differs",
    )

    result["status"] = "SAVED_ACTION_POSTPROCESSOR_PARITY_PASSED"
    result["stage"] = "completed"

except Exception as error:
    result["status"] = "SAVED_ACTION_POSTPROCESSOR_PARITY_FAILED"
    result["error_type"] = type(error).__name__
    result["error_message"] = str(error)[:1200]
    result["traceback_tail"] = traceback.format_exc()[-1400:]

print("DAY37_POST_CONTRACT_RESULT=" + json.dumps(result), flush=True)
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
            sys.executable, "-B", "-c",
            child_code, str(CHECKPOINT), str(BACKBONE),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    marker = "DAY37_POST_CONTRACT_RESULT="
    lines = [
        line[len(marker):]
        for line in completed.stdout.splitlines()
        if line.startswith(marker)
    ]

    if completed.returncode == 0 and len(lines) == 1:
        result = json.loads(lines[0])
    else:
        result = {
            "status": "POSTPROCESSOR_SUBPROCESS_FAILED",
            "returncode": completed.returncode,
            "stdout_tail": completed.stdout[-600:],
            "stderr_tail": completed.stderr[-1200:],
        }

except subprocess.TimeoutExpired:
    result = {
        "status": "POSTPROCESSOR_SUBPROCESS_TIMEOUT",
        "timeout_seconds": 120,
    }

print("Experiment status:", result["status"])

for field in (
    "stage",
    "serialized_postprocessor_restored",
    "saved_action_statistics_verified",
    "dictionary_action_input_accepted",
    "restored_postprocessing_executed",
    "factory_postprocessing_executed",
    "action_parity_verified",
    "formula_verified",
    "restored_output_type",
):
    if field in result:
        print(field + ":", result[field])

if "restored_output_keys" in result:
    print("Restored output keys:", result["restored_output_keys"])

if "action_comparison" in result:
    print("\nACTION COMPARISON")

    for key, value in result["action_comparison"].items():
        print(key + ":", value)

if "error_message" in result:
    print("Error:", result["error_message"])

if "traceback_tail" in result:
    print("Traceback:", result["traceback_tail"])

if "stderr_tail" in result:
    print("Subprocess stderr:", result["stderr_tail"])


section("2. PRESERVE SCIENTIFIC RESTRICTIONS")

passed = (
    result["status"] == "SAVED_ACTION_POSTPROCESSOR_PARITY_PASSED"
)

print(
    "Serialized action postprocessor parity:",
    "VERIFIED IN TEST" if passed else "NOT VERIFIED",
)
print("Saved preprocessor input parity: PREVIOUSLY VERIFIED")
print("Checkpoint-packaged statistics: VERIFIED")
print("Original training dataset provenance: UNVERIFIED")
print("Correct LIBERO action units/calibration: UNVERIFIED")
print("Policy inference this step: NOT EXECUTED")
print("Robot actions executed: NO")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global policy input enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("3. SAVE EXPERIMENTAL EVIDENCE")

evidence = {
    "research_day": 37,
    "block": 2,
    "substep": "serialized_action_postprocessor_input_contract",
    "baseline_commit": "a869145",
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "SAVED_POSTPROCESSOR_CONTRACT_DIAGNOSTIC_RECORDED",
    "previous_five_input_tensor_parity_verified": True,
    "runtime_result": result,
    "restored_action_postprocessing_parity_verified": passed,
    "checkpoint_training_dataset_provenance_verified": False,
    "actual_libero_action_calibration_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "model_weights_loaded_this_step": False,
    "policy_inference_executed_this_step": False,
    "robot_actions_executed": False,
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
    status() == {"?? " + x for x in PREVIOUS | {SCRIPT, OUTPUT}},
    "Unexpected repository changes: " + repr(sorted(status())),
)

print("PASS: new research evidence saved")
print("PASS: original failed diagnostic preserved")
print("PASS: checkpoint and source unchanged")
print("PASS: no model inference, simulator execution, or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")

section("DAY 37 BLOCK 2G EXPERIMENT COMPLETE")
