"""Day 35 Block 3 — inference boundary and memory audit.

Reproduce CPU preprocessing with observation-only inputs,
inspect additional output fields, statically review policy
batch accesses, and measure host/GPU memory.

No model instantiation, checkpoint loading, policy inference,
reasoning injection, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "1f9e4e9"

SCRIPT = "experiments/day35/03_audit_inference_boundary.py"
OUTPUT = "outputs/day35/03_inference_boundary_audit.json"

EXPECTED_EXTRAS = {
    "action",
    "info",
    "next.done",
    "next.reward",
    "next.truncated",
}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def status():
    output = subprocess.check_output(
        [
            "git", "status", "--porcelain",
            "--untracked-files=all",
        ],
        cwd=ROOT,
        text=True,
    )
    return set(output.splitlines())


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def read_json(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            h.update(chunk)
    return h.hexdigest()


section("DAY 35 BLOCK 3 — INFERENCE BOUNDARY AUDIT")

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
    "Repository not synchronized",
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected repository changes: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

b1 = read_json(
    "outputs/day35/01_checkpoint_architecture_audit.json"
)
b2 = read_json(
    "outputs/day35/02c_local_tokenizer_processor.json"
)

require(
    b1["status"] ==
    "CHECKPOINT_ARCHITECTURE_METADATA_AUDIT_PASSED",
    "Block 1 incomplete",
)
require(
    b2["status"] ==
    "LOCAL_TOKENIZER_PROCESSOR_DIAGNOSTIC_COMPLETED",
    "Block 2 diagnostic incomplete",
)
require(
    b2["processor_execution_verified"] is True,
    "Previous CPU processing not verified",
)
require(
    b2["original_tokenizer_provenance_verified"] is False,
    "Unsupported tokenizer provenance claim",
)

for record in (b1, b2):
    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer steps",
    )
    require(
        record["adapter_conditioning_authorized"] is False,
        "Unexpected adapter authorization",
    )
    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate changed",
        )

print("PASS: Git baseline verified")
print("PASS: previous architecture and processor evidence")
print("PASS: scientific restrictions preserved")


section("1. VERIFY INSTALLED POLICY SOURCE")

source_root = Path(
    read_json(
        "outputs/day34/01_smolvla_installation_audit.json"
    )["lerobot_source_root"]
)

policy_path = (
    source_root /
    "policies/smolvla/modeling_smolvla.py"
)

require(
    policy_path.is_file() and not policy_path.is_symlink(),
    "Installed policy source unavailable",
)

require(
    file_hash(policy_path) == b1["policy_source_sha256"],
    "Installed policy source fingerprint changed",
)

policy_tree = ast.parse(
    policy_path.read_text(encoding="utf-8")
)

policy_class = next(
    (
        node
        for node in policy_tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "SmolVLAPolicy"
    ),
    None,
)

require(
    policy_class is not None,
    "SmolVLAPolicy definition missing",
)

methods = {
    node.name: node
    for node in policy_class.body
    if isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef),
    )
}

policy_access = {}

for name in (
    "prepare_images",
    "prepare_state",
    "predict_action_chunk",
    "select_action",
    "forward",
):
    require(
        name in methods,
        "Expected policy method missing: " + name,
    )

    subscript_expressions = set()
    get_expressions = set()
    referenced_names = set()

    for node in ast.walk(methods[name]):
        if isinstance(node, ast.Subscript):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "batch"
            ):
                subscript_expressions.add(
                    ast.unparse(node)[:180]
                )

        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "batch"
        ):
            get_expressions.add(
                ast.unparse(node)[:180]
            )

        if isinstance(node, ast.Name):
            referenced_names.add(node.id)

    policy_access[name] = {
        "direct_batch_subscripts":
            sorted(subscript_expressions),
        "batch_get_calls":
            sorted(get_expressions),
        "relevant_identifiers": sorted(
            value
            for value in referenced_names
            if any(
                keyword in value.lower()
                for keyword in (
                    "image", "state", "token",
                    "action", "batch", "mask",
                )
            )
        )[:35],
    }

    print("\nPOLICY METHOD:", name)
    print(
        "  Direct batch subscripts:",
        policy_access[name]["direct_batch_subscripts"][:15],
    )
    print(
        "  Batch get calls:",
        policy_access[name]["batch_get_calls"][:15],
    )

print(
    "\nNOTE: static AST inspection is not proof "
    "that all runtime data flows have been traced."
)


section("2. LOCATE SOURCE REFERENCES TO EXTRA FIELDS")

source_matches = []

search_roots = [
    source_root / "processor",
    source_root / "policies",
    source_root / "datasets",
]

terms = (
    "next.reward",
    "next.done",
    "next.truncated",
    "Transition(",
    "PolicyAction(",
)

inspected_files = 0

for search_root in search_roots:
    if not search_root.is_dir():
        continue

    for path in sorted(search_root.rglob("*.py")):
        if path.is_symlink():
            continue
        if path.stat().st_size > 1024 * 1024:
            continue

        inspected_files += 1

        if inspected_files > 700:
            break

        lines = path.read_text(
            encoding="utf-8"
        ).splitlines()

        for line_no, line in enumerate(lines, start=1):
            if not any(term in line for term in terms):
                continue

            if len(source_matches) >= 40:
                break

            source_matches.append({
                "file": str(path.relative_to(source_root)),
                "line": line_no,
                "excerpt": line.strip()[:180],
            })

    if inspected_files > 700:
        break

print("Python source files inspected:", inspected_files)
print("Matching source lines:", len(source_matches))

for item in source_matches[:25]:
    print(
        "SOURCE:",
        item["file"],
        "line",
        item["line"],
        "|",
        item["excerpt"],
    )

print(
    "NOTE: source references suggest possible "
    "origins but do not prove dynamic provenance."
)


section("3. REPRODUCE PROCESSOR OUTPUT IN ISOLATED CPU PROCESS")

checkpoint_dir = Path(b1["checkpoint_path"]).parent
asset_dir = Path(b2["local_tokenizer_directory"])

config_path = checkpoint_dir / "config.json"

require(
    config_path.is_file() and not config_path.is_symlink(),
    "Checkpoint configuration missing",
)

config_hash_before = file_hash(config_path)

child_code = r'''
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoint = Path(sys.argv[2])
assets = Path(sys.argv[3])

sys.path.insert(0, str(root))

import torch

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

config = SmolVLAConfig.from_pretrained(str(checkpoint))
config.device = "cpu"

original_model_id = config.vlm_model_name
config.vlm_model_name = str(assets)

preprocessor, _ = make_smolvla_pre_post_processors(
    config,
    dataset_stats=None,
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
continuity = verify_instruction_tensor_audit(bundle)

if continuity["record_to_tensor_continuity"] is not True:
    raise RuntimeError("Record/tensor continuity failed")

if continuity["fresh_hdf5_tensor_continuity"] is not True:
    raise RuntimeError("Fresh HDF5 reread failed")

task = (
    "pick up the black bowl between the plate "
    "and the ramekin and place it on the plate"
)

batch = {
    key: tensor.detach().cpu().squeeze(0)
    for key, tensor in bundle.observations.items()
}
batch["task"] = task

original_keys = sorted(batch)

with torch.inference_mode():
    processed = preprocessor(batch)

if not isinstance(processed, dict):
    raise TypeError("Unexpected processor output type")

expected = set(original_keys) | {
    "observation.language.tokens",
    "observation.language.attention_mask",
}

extras = {
    key: value
    for key, value in processed.items()
    if key not in expected
}

def summarize(value):
    if value is None:
        return {
            "type": "NoneType",
            "is_none": True,
            "contains_data": False,
        }

    if isinstance(value, torch.Tensor):
        return {
            "type": "Tensor",
            "is_none": False,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "numel": value.numel(),
            "contains_data": bool(value.numel() > 0),
        }

    if isinstance(value, (str, int, float, bool)):
        return {
            "type": type(value).__name__,
            "is_none": False,
            "value": value if isinstance(
                value, (int, float, bool)
            ) else value[:100],
            "contains_data": bool(value),
        }

    if isinstance(value, dict):
        return {
            "type": "dict",
            "is_none": False,
            "keys": sorted(map(str, value.keys()))[:30],
            "contains_data": len(value) > 0,
        }

    if isinstance(value, (list, tuple)):
        return {
            "type": type(value).__name__,
            "is_none": False,
            "length": len(value),
            "contains_data": len(value) > 0,
        }

    return {
        "type": type(value).__name__,
        "is_none": False,
        "contains_data": "UNKNOWN",
    }

result = {
    "status": "CPU_OUTPUT_PROVENANCE_DIAGNOSTIC_COMPLETED",
    "supplied_input_keys": original_keys,
    "processor_output_keys": sorted(processed),
    "additional_output_keys": sorted(extras),
    "additional_output_summaries": {
        key: summarize(value)
        for key, value in extras.items()
    },
    "extra_keys_supplied_as_input": sorted(
        set(extras) & set(original_keys)
    ),
    "local_tokenizer_substitution": True,
    "original_model_id": original_model_id,
    "dataset_stats_supplied": False,
    "record_to_tensor_continuity": True,
    "policy_constructed": False,
    "checkpoint_loaded": False,
    "policy_forward_executed": False,
    "optimizer_steps": 0,
}

print("DAY35_BOUNDARY_RESULT=" + json.dumps(result))
'''

env = os.environ.copy()

env.update({
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "PYTHONDONTWRITEBYTECODE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "WANDB_MODE": "disabled",
})

completed = subprocess.run(
    [
        sys.executable,
        "-B",
        "-c",
        child_code,
        str(ROOT),
        str(checkpoint_dir),
        str(asset_dir),
    ],
    cwd=ROOT,
    env=env,
    capture_output=True,
    text=True,
    timeout=180,
    check=False,
)

marker = "DAY35_BOUNDARY_RESULT="

lines = [
    line[len(marker):]
    for line in completed.stdout.splitlines()
    if line.startswith(marker)
]

require(
    completed.returncode == 0 and len(lines) == 1,
    "Isolated CPU diagnostic failed: "
    + completed.stderr[-1200:]
    + completed.stdout[-300:],
)

dynamic = json.loads(lines[0])

require(
    dynamic["status"] ==
    "CPU_OUTPUT_PROVENANCE_DIAGNOSTIC_COMPLETED",
    "Unexpected CPU diagnostic result",
)

require(
    not dynamic["extra_keys_supplied_as_input"],
    "Additional output fields were included in source input",
)

require(
    set(dynamic["additional_output_keys"]) == EXPECTED_EXTRAS,
    "Unexpected processor additional output fields",
)

require(
    file_hash(config_path) == config_hash_before,
    "Checkpoint configuration changed during experiment",
)

print(
    "Original processor input keys:",
    dynamic["supplied_input_keys"],
)
print(
    "Additional processor output keys:",
    dynamic["additional_output_keys"],
)

for key in dynamic["additional_output_keys"]:
    summary = dynamic["additional_output_summaries"][key]
    print("\nOUTPUT:", key)
    print("  Type:", summary["type"])
    print("  Is None:", summary["is_none"])
    print("  Contains data:", summary["contains_data"])

    if "shape" in summary:
        print("  Shape:", summary["shape"])
    if "value" in summary:
        print("  Value:", summary["value"])

print("\nPASS: original input did not contain extra fields")
print("PASS: original checkpoint configuration unchanged")
print("NOTE: policy consumption of these keys is not yet verified")


section("4. CHECK HOST AND GPU MEMORY")

memory = {}

meminfo = Path("/proc/meminfo")

if meminfo.is_file():
    for line in meminfo.read_text().splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:", "SwapFree:")):
            key, value = line.split(":", 1)
            memory[key] = int(value.strip().split()[0]) * 1024

print(
    "Host available RAM MiB:",
    round(memory.get("MemAvailable", 0) / 1048576),
)
print(
    "Host total RAM MiB:",
    round(memory.get("MemTotal", 0) / 1048576),
)

gpu = {"status": "NOT_AVAILABLE"}

try:
    command = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )

    if command.returncode == 0:
        gpu = {
            "status": "PASS",
            "raw_measurement": command.stdout.strip()[:300],
        }
    else:
        gpu = {
            "status": "UNAVAILABLE",
            "error": command.stderr.strip()[:250],
        }

except (FileNotFoundError, subprocess.TimeoutExpired):
    gpu = {"status": "UNAVAILABLE"}

print("GPU memory measurement:", gpu)

print(
    "NOTE: memory availability is not proof that "
    "the checkpoint and model activations will fit."
)


section("5. SAVE RESEARCH EVIDENCE")

report = {
    "research_day": 35,
    "block": 3,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "INFERENCE_BOUNDARY_AUDIT_COMPLETED",

    "policy_source_path": str(policy_path),
    "policy_source_sha256": file_hash(policy_path),
    "static_policy_input_access": policy_access,
    "source_reference_matches": source_matches,
    "source_files_inspected": inspected_files,

    "cpu_processor_diagnostic": dynamic,
    "extra_fields_origin_fully_traced": False,
    "extra_fields_in_source_input": False,
    "extra_fields_consumption_by_policy_verified": False,

    "host_memory_bytes": memory,
    "gpu_memory": gpu,
    "model_memory_feasibility_verified": False,

    "canonical_tokenizer_identity_verified": False,
    "checkpoint_architecture_compatibility_verified": False,
    "model_constructed": False,
    "checkpoint_loaded": False,
    "policy_inference_executed": False,
    "policy_actions_generated": False,
    "full_policy_input_schema_verified": False,

    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "runtime_instruction_authenticated": False,
    "oracle_free_runtime_dataflow_verified": False,
    "global_adapter_enforcement_verified": False,
    "adapter_conditioning_authorized": False,

    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,

    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

output = ROOT / OUTPUT

with output.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")

require(
    status() == {"?? " + SCRIPT, "?? " + OUTPUT},
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

print("PASS: structured Block 3 evidence saved")
print("PASS: no unrelated repository modifications")
print("PASS: no model weights loaded")
print("PASS: no policy forward pass or action generation")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: optimizer steps remain ZERO")

section("DAY 35 BLOCK 3 INFERENCE BOUNDARY AUDIT COMPLETE")
