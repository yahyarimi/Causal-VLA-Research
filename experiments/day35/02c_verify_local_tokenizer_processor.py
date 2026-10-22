"""Day 35 Block 2 — local tokenizer and processor validation.

Uses local tokenizer assets only. The checkpoint config is
modified temporarily in memory, never written to disk.

No SmolVLA policy construction, model weight loading,
action generation, reasoning injection, or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "5a84bcf"

SCRIPT = "experiments/day35/02c_verify_local_tokenizer_processor.py"
OUTPUT = "outputs/day35/02c_local_tokenizer_processor.json"

PRIOR_FILES = {
    "experiments/day35/02_test_processor_inputs.py",
    "experiments/day35/02b_audit_tokenizer_assets.py",
    "outputs/day35/02_processor_input_diagnostics.json",
    "outputs/day35/02b_tokenizer_assets.json",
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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 35 BLOCK 2 — LOCAL TOKENIZER AND PROCESSOR TEST")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 35 Block 1 commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Git repository not synchronized",
)

expected_status = {
    "?? " + name for name in PRIOR_FILES | {SCRIPT}
}

require(
    status() == expected_status,
    "Unexpected working-tree changes: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite research evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

asset_audit = json.loads(
    (ROOT / "outputs/day35/02b_tokenizer_assets.json")
    .read_text(encoding="utf-8")
)

diagnostic = json.loads(
    (ROOT / "outputs/day35/02_processor_input_diagnostics.json")
    .read_text(encoding="utf-8")
)

require(
    asset_audit["status"] ==
    "OFFLINE_TOKENIZER_ASSET_AUDIT_COMPLETED",
    "Tokenizer asset audit incomplete",
)
require(
    diagnostic["results"]["config"]["status"] == "PASS",
    "Previous config load did not pass",
)
require(
    diagnostic["results"]["libero_observation"]["status"] == "PASS",
    "Previous LIBERO observation test did not pass",
)

asset_dir = (
    ROOT.parent / "checkpoints" / "smolvlm_backbone_assets"
)
checkpoint_dir = (
    ROOT.parent / "checkpoints" / "smolvla_libero"
)

require(
    asset_dir.is_dir() and not asset_dir.is_symlink(),
    "Local tokenizer directory unavailable",
)
require(
    checkpoint_dir.is_dir(),
    "Local SmolVLA checkpoint directory unavailable",
)

for name in (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
):
    path = asset_dir / name
    require(
        path.is_file() and not path.is_symlink(),
        "Required local tokenizer candidate missing: " + name,
    )

print("PASS: Day 35 Block 1 baseline verified")
print("PASS: previous Block 2 diagnostics verified")
print("PASS: local tokenizer candidate files present")
print("Tokenizer assets:", asset_dir)
print("Checkpoint:", checkpoint_dir)
print("PASS: no unrelated repository modifications")


section("1. TEST LOCAL TOKENIZER AND PROCESSOR ON CPU")

child_code = r'''
import json
import sys
from pathlib import Path
from hashlib import sha256

root = Path(sys.argv[1])
asset_dir = Path(sys.argv[2])
checkpoint_dir = Path(sys.argv[3])

sys.path.insert(0, str(root))

def failed(error):
    return {
        "status": "FAILED",
        "error_type": type(error).__name__,
        "message": str(error)[:600],
    }

result = {
    "tokenizer_metadata": {"status": "NOT_TESTED"},
    "tokenizer_load": {"status": "NOT_TESTED"},
    "processor_factory": {"status": "NOT_TESTED"},
    "libero_input": {"status": "NOT_TESTED"},
    "processor_execution": {"status": "NOT_TESTED"},
    "checkpoint_config_modified_on_disk": False,
    "policy_constructed": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "policy_actions_generated": False,
    "adapter_conditioning_authorized": False,
    "optimizer_steps": 0,
}

task_text = (
    "pick up the black bowl between the plate "
    "and the ramekin and place it on the plate"
)

config = None
preprocessor = None
batch = None

try:
    original = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    metadata = json.loads(
        (asset_dir / "tokenizer_config.json").read_text(encoding="utf-8")
    )

    result["tokenizer_metadata"] = {
        "status": "PASS",
        "required_model_id": original.get("vlm_model_name"),
        "tokenizer_class_declared": metadata.get("tokenizer_class"),
        "name_or_path_declared": metadata.get("name_or_path"),
        "original_name_or_path_declared":
            metadata.get("_name_or_path"),
        "identity_verified": False,
        "tokenizer_config_keys": sorted(metadata.keys())[:40],
        "tokenizer_json_sha256": sha256(
            (asset_dir / "tokenizer.json").read_bytes()
        ).hexdigest(),
    }
except Exception as error:
    result["tokenizer_metadata"] = failed(error)

try:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(asset_dir),
        local_files_only=True,
        trust_remote_code=False,
    )

    encoded = tokenizer(
        task_text + "\n",
        truncation=True,
        max_length=48,
        return_tensors="pt",
    )

    count = int(encoded["input_ids"].shape[-1])
    if count == 0 or count > 48:
        raise ValueError("Unexpected tokenizer sequence length")

    result["tokenizer_load"] = {
        "status": "PASS",
        "tokenizer_class": type(tokenizer).__name__,
        "vocabulary_size": len(tokenizer),
        "token_count": count,
        "has_attention_mask": "attention_mask" in encoded,
        "local_assets_used": True,
        "correct_original_tokenizer_provenance_verified": False,
    }
except Exception as error:
    result["tokenizer_load"] = failed(error)

try:
    from lerobot.policies.smolvla.configuration_smolvla import (
        SmolVLAConfig,
    )
    from lerobot.policies.smolvla.processor_smolvla import (
        make_smolvla_pre_post_processors,
    )

    config = SmolVLAConfig.from_pretrained(str(checkpoint_dir))
    original_model_name = config.vlm_model_name
    config.device = "cpu"

    # Only this local Python object is changed.
    config.vlm_model_name = str(asset_dir)

    preprocessor, postprocessor = (
        make_smolvla_pre_post_processors(
            config,
            dataset_stats=None,
        )
    )

    result["processor_factory"] = {
        "status": "PASS",
        "preprocessor_type": type(preprocessor).__name__,
        "postprocessor_type": type(postprocessor).__name__,
        "original_vlm_model_name": original_model_name,
        "temporary_tokenizer_path_used": True,
        "dataset_stats_supplied": False,
    }
except Exception as error:
    result["processor_factory"] = failed(error)

try:
    import torch
    from src.reasoning.bound_instruction_contract import (
        read_local_observation_instruction,
    )
    from src.reasoning.bound_instruction_tensor_boundary import (
        build_instruction_tensor_audit,
        verify_instruction_tensor_audit,
    )

    day31 = json.loads(
        (
            root / "outputs/day31/01_instruction_acquisition_audit.json"
        ).read_text(encoding="utf-8")
    )

    record = read_local_observation_instruction(
        day31["source_task_file"],
        day31["source_episode"],
        day31["source_timestep"],
    )

    bundle = build_instruction_tensor_audit(record)
    verification = verify_instruction_tensor_audit(bundle)

    if verification["record_to_tensor_continuity"] is not True:
        raise ValueError("Observation tensor continuity failed")
    if verification["fresh_hdf5_tensor_continuity"] is not True:
        raise ValueError("Fresh HDF5 tensor continuity failed")

    required_shapes = {
        "observation.images.image": [1, 3, 256, 256],
        "observation.images.image2": [1, 3, 256, 256],
        "observation.state": [1, 8],
    }

    observed_shapes = {
        key: list(tensor.shape)
        for key, tensor in bundle.observations.items()
    }

    if observed_shapes != required_shapes:
        raise ValueError("LIBERO observation dimensions differ")

    batch = {
        key: value.detach().cpu().squeeze(0)
        for key, value in bundle.observations.items()
    }

    batch["task"] = task_text

    result["libero_input"] = {
        "status": "PASS",
        "source_episode": str(day31["source_episode"]),
        "source_timestep": int(day31["source_timestep"]),
        "observation_shapes": observed_shapes,
        "tensor_continuity_verified": True,
        "task_provenance": "diagnostic recorded-task text",
        "live_task_authenticity_verified": False,
        "gold_reasoning_included": False,
        "expert_future_actions_included": False,
    }
except Exception as error:
    result["libero_input"] = failed(error)

if preprocessor is not None and batch is not None:
    try:
        import torch

        with torch.inference_mode():
            processed = preprocessor(batch)

        if not isinstance(processed, dict):
            raise TypeError(
                "Processor returned " + type(processed).__name__
            )

        tensors = {
            key: value for key, value in processed.items()
            if isinstance(value, torch.Tensor)
        }

        for key, tensor in tensors.items():
            if tensor.device.type != "cpu":
                raise RuntimeError(
                    "Non-CPU output detected: " + key
                )

        result["processor_execution"] = {
            "status": "PASS",
            "output_keys": sorted(processed.keys()),
            "tensor_shapes": {
                key: list(value.shape)
                for key, value in tensors.items()
            },
            "tensor_dtypes": {
                key: str(value.dtype)
                for key, value in tensors.items()
            },
            "all_output_tensors_on_cpu": True,
            "complete_smolvla_input_schema_verified": False,
            "task_authenticity_verified": False,
        }
    except Exception as error:
        result["processor_execution"] = failed(error)

print("DAY35_LOCAL_RESULT=" + json.dumps(result))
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

try:
    process = subprocess.run(
        [
            sys.executable, "-B", "-c", child_code,
            str(ROOT), str(asset_dir), str(checkpoint_dir),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )

    prefix = "DAY35_LOCAL_RESULT="
    parsed_lines = [
        line[len(prefix):]
        for line in process.stdout.splitlines()
        if line.startswith(prefix)
    ]

    require(
        process.returncode == 0 and len(parsed_lines) == 1,
        "Child diagnostic failed: "
        + process.stderr[-900:]
        + process.stdout[-400:],
    )

    result = json.loads(parsed_lines[0])

except subprocess.TimeoutExpired:
    result = {
        "diagnostic": {
            "status": "TIMEOUT",
            "message": "Isolated CPU diagnostic timed out",
        }
    }

for name in (
    "tokenizer_metadata",
    "tokenizer_load",
    "processor_factory",
    "libero_input",
    "processor_execution",
):
    item = result.get(name, {"status": "NOT_COMPLETED"})
    print("\nTEST:", name)
    print("STATUS:", item["status"])

    for key, value in item.items():
        if key == "status":
            continue
        displayed = repr(value)
        if len(displayed) > 550:
            displayed = displayed[:550] + "..."
        print(" ", key + ":", displayed)


section("2. SAVE EXPERIMENTAL EVIDENCE")

report = {
    "research_day": 35,
    "block": 2,
    "substep": "local_tokenizer_processor_execution",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "LOCAL_TOKENIZER_PROCESSOR_DIAGNOSTIC_COMPLETED",
    "local_tokenizer_directory": str(asset_dir),
    "results": result,
    "tokenizer_loading_verified": (
        result.get("tokenizer_load", {}).get("status") == "PASS"
    ),
    "processor_construction_verified": (
        result.get("processor_factory", {}).get("status") == "PASS"
    ),
    "processor_execution_verified": (
        result.get("processor_execution", {}).get("status") == "PASS"
    ),
    "original_tokenizer_provenance_verified": False,
    "complete_policy_input_schema_verified": False,
    "model_checkpoint_loaded": False,
    "policy_inference_executed": False,
    "policy_actions_generated": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_input_verified": False,
    "runtime_instruction_authenticated": False,
    "global_adapter_enforcement_verified": False,
    "adapter_conditioning_authorized": False,
    "training_readiness": False,
    "training_performed": False,
    "optimizer_steps": 0,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

output_path = ROOT / OUTPUT
output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")

require(
    status() == expected_status | {"?? " + OUTPUT},
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

print("PASS: diagnostic evidence saved")
print("PASS: original checkpoint configuration unchanged")
print("PASS: no model weights loaded")
print("PASS: no policy forward pass")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: optimizer steps remain ZERO")
print("Block 2: LOCAL TOKENIZER DIAGNOSTIC COMPLETE")

section("DAY 35 BLOCK 2 LOCAL TOKENIZER TEST COMPLETE")
