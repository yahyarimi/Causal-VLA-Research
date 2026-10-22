"""Day 35 Block 2: offline CPU processor feasibility.

Runs an isolated diagnostic process to test the locally
installed SmolVLA configuration, tokenizer, processor factory,
and preparation of one recorded LIBERO observation.

No SmolVLA policy construction, checkpoint loading,
policy inference, action generation, reasoning injection,
optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
import ast
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "experiments/day35/02_test_processor_inputs.py"
OUTPUT = "outputs/day35/02_processor_input_diagnostics.json"
BASELINE = "5a84bcf"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


section("DAY 35 BLOCK 2 — PROCESSOR AND LIBERO INPUT TEST")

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

working_tree = set(
    subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT, text=True
    ).splitlines()
)

require(
    working_tree == {"?? " + SCRIPT},
    "Unexpected repository changes: " + repr(working_tree),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

b1 = json.loads(
    (ROOT / "outputs/day35/01_checkpoint_architecture_audit.json")
    .read_text(encoding="utf-8")
)

require(
    b1["status"] == "CHECKPOINT_ARCHITECTURE_METADATA_AUDIT_PASSED",
    "Block 1 evidence incomplete",
)
require(
    b1["optimizer_steps"] == 0,
    "Previous optimizer steps not zero",
)

for gate in ("G5", "G6", "G7"):
    require(
        b1["gates"][gate] == "UNVERIFIED",
        "Previous research gate changed",
    )

checkpoint_dir = Path(b1["checkpoint_path"]).parent
require(checkpoint_dir.is_dir(), "Checkpoint directory missing")

print("PASS: Block 1 closing commit verified")
print("PASS: Block 1 research evidence verified")
print("PASS: repository clean apart from this script")
print("Checkpoint directory:", checkpoint_dir)


section("1. RUN ISOLATED OFFLINE CPU DIAGNOSTICS")

child_code = r'''
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoint_dir = Path(sys.argv[2])
sys.path.insert(0, str(root))

result = {
    "config": {"status": "NOT_TESTED"},
    "tokenizer": {"status": "NOT_TESTED"},
    "processor_factory": {"status": "NOT_TESTED"},
    "libero_observation": {"status": "NOT_TESTED"},
    "processor_execution": {"status": "NOT_TESTED"},
    "policy_constructed": False,
    "checkpoint_loaded": False,
    "policy_forward_executed": False,
    "policy_actions_generated": False,
    "adapter_conditioning_authorized": False,
    "optimizer_steps": 0,
}

def failure(error):
    return {
        "status": "FAILED",
        "error_type": type(error).__name__,
        "message": str(error)[:550],
    }

config = None
processor = None
batch = None

# Load ONLY the local policy configuration.
try:
    from lerobot.policies.smolvla.configuration_smolvla import (
        SmolVLAConfig,
    )

    config = SmolVLAConfig.from_pretrained(
        str(checkpoint_dir)
    )
    config.device = "cpu"

    result["config"] = {
        "status": "PASS",
        "policy_type": getattr(config, "type", None),
        "device": str(config.device),
        "max_state_dim": config.max_state_dim,
        "max_action_dim": config.max_action_dim,
        "n_obs_steps": config.n_obs_steps,
    }
except Exception as error:
    result["config"] = failure(error)

# Check the language tokenizer independently, strictly offline.
try:
    from transformers import AutoTokenizer

    config_json = json.loads(
        (checkpoint_dir / "config.json").read_text()
    )
    tokenizer_name = config_json["vlm_model_name"]

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        local_files_only=True,
        trust_remote_code=False,
    )

    task_text = (
        "pick up the black bowl between the plate "
        "and the ramekin and place it on the plate"
    )

    tokens = tokenizer(
        task_text + "\n",
        truncation=True,
        max_length=48,
        return_tensors="pt",
    )

    result["tokenizer"] = {
        "status": "PASS",
        "model_name": tokenizer_name,
        "token_count": int(tokens["input_ids"].shape[-1]),
        "has_attention_mask": "attention_mask" in tokens,
        "task_source": "diagnostic recorded-task text",
        "task_authenticity_verified": False,
    }
except Exception as error:
    result["tokenizer"] = failure(error)

# Build the pre/post processor without constructing the model.
if config is not None:
    try:
        from lerobot.policies.smolvla.processor_smolvla import (
            make_smolvla_pre_post_processors,
        )

        processor, postprocessor = (
            make_smolvla_pre_post_processors(
                config,
                dataset_stats=None,
            )
        )

        result["processor_factory"] = {
            "status": "PASS",
            "preprocessor_class": type(processor).__name__,
            "postprocessor_class": type(postprocessor).__name__,
            "dataset_stats_supplied": False,
        }
    except Exception as error:
        result["processor_factory"] = failure(error)

# Re-read the existing real LIBERO observation.
# No future actions, success labels or gold reasoning are used.
try:
    import torch

    from src.reasoning.bound_instruction_contract import (
        read_local_observation_instruction,
    )
    from src.reasoning.bound_instruction_tensor_boundary import (
        build_instruction_tensor_audit,
    )

    day31 = json.loads(
        (
            root /
            "outputs/day31/01_instruction_acquisition_audit.json"
        ).read_text()
    )

    record = read_local_observation_instruction(
        day31["source_task_file"],
        day31["source_episode"],
        day31["source_timestep"],
    )

    bundle = build_instruction_tensor_audit(record)

    expected_shapes = {
        "observation.images.image": [1, 3, 256, 256],
        "observation.images.image2": [1, 3, 256, 256],
        "observation.state": [1, 8],
    }

    shapes = {
        key: list(value.shape)
        for key, value in bundle.observations.items()
    }

    if shapes != expected_shapes:
        raise ValueError(
            "LIBERO observation shapes differ from "
            "the verified Day 34 configuration"
        )

    batch = {
        key: value.detach().cpu().squeeze(0)
        for key, value in bundle.observations.items()
    }

    for key, tensor in batch.items():
        if not bool(torch.isfinite(tensor.float()).all()):
            raise ValueError(
                "Non-finite observation values: " + key
            )

    batch["task"] = (
        "pick up the black bowl between the plate "
        "and the ramekin and place it on the plate"
    )

    result["libero_observation"] = {
        "status": "PASS",
        "source": "recorded LIBERO-Spatial TRAIN",
        "episode": str(day31["source_episode"]),
        "timestep": int(day31["source_timestep"]),
        "batched_source_shapes": shapes,
        "processor_input_shapes": {
            key: list(value.shape)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        },
        "task_source": "diagnostic recorded-task text",
        "runtime_task_authenticity_verified": False,
        "expert_future_actions_included": False,
        "gold_reasoning_included": False,
    }

except Exception as error:
    result["libero_observation"] = failure(error)

# Execute only the preprocessing pipeline, on CPU,
# and only if construction and observation reading succeeded.
if processor is not None and batch is not None:
    try:
        import torch

        with torch.inference_mode():
            prepared = processor(batch)

        if not isinstance(prepared, dict):
            raise TypeError(
                "Processor output is not a dictionary: "
                + type(prepared).__name__
            )

        output_shapes = {}
        output_dtypes = {}
        output_devices = {}

        for key, value in prepared.items():
            if isinstance(value, torch.Tensor):
                output_shapes[key] = list(value.shape)
                output_dtypes[key] = str(value.dtype)
                output_devices[key] = str(value.device)

        result["processor_execution"] = {
            "status": "PASS",
            "output_keys": sorted(prepared.keys()),
            "tensor_shapes": output_shapes,
            "tensor_dtypes": output_dtypes,
            "tensor_devices": output_devices,
            "policy_input_schema_fully_verified": False,
        }

    except Exception as error:
        result["processor_execution"] = failure(error)

print("DAY35_CHILD_RESULT=" + json.dumps(result))
'''

env = os.environ.copy()
env.update({
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "WANDB_MODE": "disabled",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONDONTWRITEBYTECODE": "1",
    "CUDA_VISIBLE_DEVICES": "",
})

try:
    completed = subprocess.run(
        [
            sys.executable, "-B", "-c", child_code,
            str(ROOT), str(checkpoint_dir),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )

    marker = "DAY35_CHILD_RESULT="
    lines = [
        line[len(marker):]
        for line in completed.stdout.splitlines()
        if line.startswith(marker)
    ]

    require(
        completed.returncode == 0 and len(lines) == 1,
        "Diagnostic process failed: "
        + completed.stderr[-1100:]
        + " "
        + completed.stdout[-400:],
    )

    results = json.loads(lines[0])

except subprocess.TimeoutExpired:
    results = {
        "diagnostic_process": {
            "status": "TIMEOUT",
            "message": "Offline diagnostic exceeded 150 seconds",
        }
    }

for name in (
    "config",
    "tokenizer",
    "processor_factory",
    "libero_observation",
    "processor_execution",
):
    entry = results.get(name, {"status": "NOT_COMPLETED"})
    print("\nTEST:", name)
    print("STATUS:", entry.get("status"))

    for key, value in entry.items():
        if key != "status":
            displayed = repr(value)
            if len(displayed) > 650:
                displayed = displayed[:650] + "..."
            print(" ", key + ":", displayed)


section("2. SAVE DIAGNOSTIC EVIDENCE")

evidence = {
    "research_day": 35,
    "block": 2,
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "PROCESSOR_DIAGNOSTIC_COMPLETED",
    "offline_execution": True,
    "cpu_only_requested": True,
    "checkpoint_directory": str(checkpoint_dir),
    "results": results,
    "checkpoint_model_weights_loaded": False,
    "policy_inference_executed": False,
    "policy_actions_generated": False,
    "processor_execution_verified": (
        results.get("processor_execution", {}).get("status")
        == "PASS"
    ),
    "complete_policy_input_schema_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "runtime_instruction_authenticated": False,
    "oracle_free_runtime_dataflow_verified": False,
    "global_adapter_enforcement_verified": False,
    "adapter_conditioning_authorized": False,
    "optimizer_steps": 0,
    "training_readiness": False,
    "training_performed": False,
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

working_tree = set(
    subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT,
        text=True,
    ).splitlines()
)

require(
    working_tree == {"?? " + SCRIPT, "?? " + OUTPUT},
    "Unexpected repository modifications: "
    + repr(working_tree),
)

print("PASS: diagnostic evidence saved")
print("PASS: no unrelated repository modifications")
print("PASS: no policy model or checkpoint loaded")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: optimizer steps remain ZERO")
print("Block 2: DIAGNOSTIC COMPLETE; CLOSURE PENDING")

section("DAY 35 BLOCK 2 DIAGNOSTIC COMPLETE")
