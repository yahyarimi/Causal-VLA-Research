"""Day 37 Block 1b — typed postprocessor and normalization probe.

Use the installed LeRobot policy-action interface to test
the SmolVLA postprocessor, first without dataset statistics,
then with explicitly artificial statistics.

No checkpoint loading, policy inference, robot execution,
adapter conditioning, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "9a65a1b"

SCRIPT = "experiments/day37/01b_test_typed_postprocessor.py"
OUTPUT = "outputs/day37/01b_typed_postprocessor.json"

CHECKPOINT = ROOT.parent / "checkpoints/smolvla_libero"
ASSETS = ROOT.parent / "checkpoints/smolvlm_backbone_assets"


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


section("DAY 37 BLOCK 1B — TYPED ACTION POSTPROCESSOR")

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

expected_initial = {
    "?? experiments/day37/01_audit_tokenizer_normalization.py",
    "?? outputs/day37/01_tokenizer_normalization_audit.json",
    "?? " + SCRIPT,
}

require(
    status() == expected_initial,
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

previous = json.loads(
    (
        ROOT /
        "outputs/day37/01_tokenizer_normalization_audit.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"] ==
    "TOKENIZER_NORMALIZATION_DIAGNOSTIC_COMPLETED",
    "Previous Day 37 diagnostic incomplete",
)

require(
    previous["dynamic_processor_diagnostic"]["status"] ==
    "OFFLINE_PROCESSOR_SEMANTICS_AUDIT_COMPLETED",
    "Previous dynamic processor diagnostic incomplete",
)

require(
    previous["dynamic_processor_diagnostic"][
        "postprocessor_probe_succeeded"
    ] is False,
    "Previous failed type test not recorded",
)

require(
    previous["optimizer_steps"] == 0,
    "Previous optimizer steps changed",
)

require(
    previous["adapter_conditioning_authorized"] is False,
    "Adapter conditioning unexpectedly authorized",
)

print("PASS: Day 36 baseline verified")
print("PASS: previous Day 37 audit verified")
print("PASS: earlier dictionary-input failure preserved")
print("PASS: repository modifications scoped correctly")


section("1. TEST INSTALLED POSTPROCESSOR USING POLICY ACTION TENSORS")

child_code = r'''
import json
import sys
from pathlib import Path

checkpoint = Path(sys.argv[1])
assets = Path(sys.argv[2])

result = {
    "status": "NOT_STARTED",
    "actual_checkpoint_weights_loaded": False,
    "policy_inference_executed": False,
    "robot_actions_executed": False,
    "synthetic_statistics_used_only_for_diagnostic": True,
    "authentic_training_stats_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "action_calibration_verified": False,
    "optimizer_steps": 0,
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def summarize(tensor):
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "finite": bool(tensor.isfinite().all()),
        "minimum": float(tensor.min().item()),
        "maximum": float(tensor.max().item()),
    }

try:
    import torch
    from transformers import GPT2Tokenizer

    from lerobot.policies.smolvla.configuration_smolvla import (
        SmolVLAConfig,
    )
    from lerobot.policies.smolvla.processor_smolvla import (
        make_smolvla_pre_post_processors,
    )

    result["stage"] = "inspect_policy_action_type"

    # Check installed interface rather than assuming a
    # particular version of LeRobot.
    from lerobot.processor import PolicyAction

    result["policy_action_symbol"] = repr(PolicyAction)
    result["policy_action_is_tensor_alias"] = (
        PolicyAction is torch.Tensor
    )

    result["stage"] = "load_configuration"

    config = SmolVLAConfig.from_pretrained(str(checkpoint))
    config.device = "cpu"
    config.vlm_model_name = str(assets)

    result["configured_mapping"] = {
        str(key): str(value)
        for key, value in config.normalization_mapping.items()
    }

    result["stage"] = "construct_no_stats_pipeline"

    pre, post = make_smolvla_pre_post_processors(
        config,
        dataset_stats=None,
    )

    result["preprocessor_steps"] = [
        type(step).__name__
        for step in pre.steps
    ]
    result["postprocessor_steps"] = [
        type(step).__name__
        for step in post.steps
    ]

    result["postprocessor_stats_status"] = []

    for step in post.steps:
        if "Unnormalizer" in type(step).__name__:
            stats = getattr(step, "stats", None)

            result["postprocessor_stats_status"].append({
                "step": type(step).__name__,
                "stats_is_none": stats is None,
                "stats_keys": (
                    sorted(str(k) for k in stats)
                    if isinstance(stats, dict)
                    else []
                ),
            })

    result["stage"] = "typed_no_stats_probe"

    # Artificial diagnostic only. Not a model prediction.
    artificial_action = torch.linspace(
        -1.0,
        1.0,
        steps=350,
        dtype=torch.float32,
    ).reshape(1, 50, 7)

    with torch.inference_mode():
        no_stats_output = post(artificial_action.clone())

    require(
        isinstance(no_stats_output, torch.Tensor),
        "Postprocessor did not return an action tensor",
    )

    require(
        no_stats_output.shape == artificial_action.shape,
        "No-stats output shape mismatch",
    )

    require(
        bool(torch.isfinite(no_stats_output).all()),
        "No-stats output contained nonfinite values",
    )

    difference = (
        no_stats_output.float()
        - artificial_action.float()
    )

    result["no_stats_typed_probe"] = {
        "status": "PASS",
        "input_type": type(artificial_action).__name__,
        "output_type": type(no_stats_output).__name__,
        "output": summarize(no_stats_output),
        "unchanged": bool(
            torch.equal(no_stats_output, artificial_action)
        ),
        "max_abs_difference": float(
            difference.abs().max().item()
        ),
    }

    result["stage"] = "synthetic_stats_probe"

    # These statistics are deliberately invented to test
    # behavior. They MUST NOT be used for LIBERO rollout.
    mean = torch.tensor(
        [1., 2., 3., 4., 5., 6., 7.],
        dtype=torch.float32,
    )
    std = torch.tensor(
        [2., 2., 2., 2., 2., 2., 2.],
        dtype=torch.float32,
    )

    synthetic_stats = {
        "action": {
            "mean": mean,
            "std": std,
        },
        "observation.state": {
            "mean": torch.zeros(8),
            "std": torch.ones(8),
        },
    }

    try:
        _, synthetic_post = make_smolvla_pre_post_processors(
            config,
            dataset_stats=synthetic_stats,
        )

        with torch.inference_mode():
            transformed = synthetic_post(
                artificial_action.clone()
            )

        require(
            isinstance(transformed, torch.Tensor),
            "Synthetic-stats output is not an action tensor",
        )
        require(
            transformed.shape == artificial_action.shape,
            "Synthetic-stats shape mismatch",
        )
        require(
            bool(torch.isfinite(transformed).all()),
            "Synthetic-stats output nonfinite",
        )

        expected = artificial_action * std + mean

        deviation = float(
            (transformed.float() - expected)
            .abs().max().item()
        )

        result["synthetic_stats_probe"] = {
            "status": "PASS",
            "output": summarize(transformed),
            "formula_tested": "action * artificial_std + artificial_mean",
            "max_abs_deviation_from_formula": deviation,
            "formula_agrees_within_1e_5": deviation < 1e-5,
            "artificial_mean": mean.tolist(),
            "artificial_std": std.tolist(),
            "not_checkpoint_training_statistics": True,
        }

    except Exception as error:
        result["synthetic_stats_probe"] = {
            "status": "DIAGNOSTIC_FAILED",
            "error_type": type(error).__name__,
            "error_message": str(error)[:800],
            "not_checkpoint_training_statistics": True,
        }

    result["stage"] = "tokenizer_newline_probe"

    tokenizer = GPT2Tokenizer.from_pretrained(
        str(assets),
        local_files_only=True,
    )

    instruction = (
        "pick up the black bowl between the plate "
        "and the ramekin and place it on the plate"
    )

    ids_plain = tokenizer(
        instruction,
        add_special_tokens=True,
    )["input_ids"]

    ids_newline = tokenizer(
        instruction + "\n",
        add_special_tokens=True,
    )["input_ids"]

    result["newline_tokenization"] = {
        "plain_token_count": len(ids_plain),
        "newline_token_count": len(ids_newline),
        "new_line_changes_token_ids": ids_plain != ids_newline,
        "newline_token_sequence_extends_plain": (
            ids_newline[:len(ids_plain)] == ids_plain
        ),
    }

    result["status"] = "TYPED_POSTPROCESSOR_DIAGNOSTIC_COMPLETED"
    result["stage"] = "completed"

except Exception as error:
    result["status"] = "TYPED_POSTPROCESSOR_DIAGNOSTIC_FAILED"
    result["error_type"] = type(error).__name__
    result["error_message"] = str(error)[:1200]

print("DAY37_TYPED_RESULT=" + json.dumps(result), flush=True)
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

completed = subprocess.run(
    [
        sys.executable,
        "-B",
        "-c",
        child_code,
        str(CHECKPOINT),
        str(ASSETS),
    ],
    cwd=ROOT,
    env=env,
    text=True,
    capture_output=True,
    timeout=120,
    check=False,
)

marker = "DAY37_TYPED_RESULT="

lines = [
    line[len(marker):]
    for line in completed.stdout.splitlines()
    if line.startswith(marker)
]

if completed.returncode == 0 and len(lines) == 1:
    result = json.loads(lines[0])
else:
    result = {
        "status": "TYPED_POSTPROCESSOR_PROCESS_FAILED",
        "returncode": completed.returncode,
        "stderr_tail": completed.stderr[-1400:],
        "stdout_tail": completed.stdout[-500:],
    }

print("Diagnostic status:", result["status"])

if "error_message" in result:
    print("Error type:", result.get("error_type"))
    print("Error message:", result["error_message"])

if "stderr_tail" in result:
    print("Process stderr:", result["stderr_tail"])

if "policy_action_symbol" in result:
    print("Installed PolicyAction:", result["policy_action_symbol"])
    print(
        "PolicyAction is torch.Tensor:",
        result["policy_action_is_tensor_alias"],
    )

if "postprocessor_steps" in result:
    print(
        "Postprocessor stages:",
        result["postprocessor_steps"],
    )
    print(
        "Postprocessor statistics:",
        result["postprocessor_stats_status"],
    )

if "no_stats_typed_probe" in result:
    probe = result["no_stats_typed_probe"]

    print("\nNo-statistics typed probe:")
    print("Status:", probe["status"])
    print("Output shape:", probe["output"]["shape"])
    print("Output unchanged:", probe["unchanged"])
    print(
        "Maximum absolute difference:",
        probe["max_abs_difference"],
    )

if "synthetic_stats_probe" in result:
    probe = result["synthetic_stats_probe"]

    print("\nArtificial-statistics diagnostic:")
    print("Status:", probe["status"])

    if probe["status"] == "PASS":
        print(
            "Formula agreement:",
            probe["formula_agrees_within_1e_5"],
        )
        print(
            "Maximum formula deviation:",
            probe["max_abs_deviation_from_formula"],
        )
    else:
        print(
            "Diagnostic error:",
            probe.get("error_message"),
        )

if "newline_tokenization" in result:
    print("\nTokenizer newline test:")

    for key, value in result[
        "newline_tokenization"
    ].items():
        print(key + ":", value)


section("2. SCIENTIFIC INTERPRETATION")

print("Previous genuine SmolVLA inference: VERIFIED")
print("Installed postprocessor semantics: DIAGNOSTIC ONLY")
print("Artificial action statistics: NOT CANONICAL")
print("Canonical dataset statistics: UNVERIFIED")
print("Actual LIBERO action scaling: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Robot actions executed: NO")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("3. SAVE STRUCTURED DIAGNOSTIC EVIDENCE")

evidence = {
    "research_day": 37,
    "block": 1,
    "substep": "typed_postprocessor_probe",
    "baseline_commit": BASELINE,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "TYPED_POSTPROCESSOR_PROBE_RECORDED",
    "previous_audit_completed": True,
    "runtime_result": result,
    "canonical_dataset_statistics_verified": False,
    "canonical_tokenizer_identity_verified": False,
    "actual_libero_action_scaling_verified": False,
    "actual_model_weights_loaded_this_step": False,
    "policy_inference_executed_this_step": False,
    "robot_actions_executed": False,
    "global_policy_input_enforcement_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "runtime_instruction_authenticated": False,
    "oracle_free_runtime_dataflow_globally_verified": False,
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
    status() == expected_initial | {"?? " + OUTPUT},
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

print("PASS: typed postprocessor diagnostic evidence saved")
print("PASS: no checkpoint weights loaded")
print("PASS: no policy forward pass or simulator action")
print("PASS: prior research restrictions preserved")

section("DAY 37 BLOCK 1B DIAGNOSTIC COMPLETE")
