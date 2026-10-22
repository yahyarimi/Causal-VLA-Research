"""Day 36 Block 2: SmolVLA checkpoint/model architecture compatibility.

Attempt real SmolVLAPolicy construction on PyTorch's meta device
and compare model state_dict keys/shapes against the local
Safetensors checkpoint header.

Offline, isolated, CUDA-disabled. No checkpoint tensor payload
loading, model forward pass, optimizer or training.

Failed model construction is evidence of an unresolved dependency,
not proof that the checkpoint is incompatible.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import os
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "a063cc7"

SCRIPT = "experiments/day36/02_test_meta_checkpoint_compatibility.py"
OUTPUT = "outputs/day36/02_meta_checkpoint_compatibility.json"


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


def read_json(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def section(name):
    print("\n" + "=" * 68)
    print(name)
    print("=" * 68)


def file_sha256(path):
    h = sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


section("DAY 36 BLOCK 2 — META CHECKPOINT COMPATIBILITY")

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
    "Repository not synchronized",
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

b1 = read_json("outputs/day36/01_inference_input_boundary.json")
day35 = read_json("outputs/day35/04_final_gate_review.json")

require(
    b1["status"] == "LOCAL_INFERENCE_BOUNDARY_TEST_PASSED",
    "Block 1 evidence incomplete",
)
require(
    b1["negative_tests_passed"] == 10,
    "Previous negative tests incomplete",
)
require(
    day35["checkpoint_tensor_count"] == 788,
    "Previous checkpoint inventory changed",
)

for record in (b1, day35):
    require(
        record["optimizer_steps"] == 0,
        "Unexpected previous optimizer steps",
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

print("PASS: Block 1 closing commit verified")
print("PASS: existing research evidence verified")
print("PASS: scientific restrictions preserved")


section("1. VERIFY LOCAL MODEL AND CHECKPOINT ASSETS")

previous = read_json(
    "outputs/day35/01_checkpoint_architecture_audit.json"
)

checkpoint_path = Path(previous["checkpoint_path"])
checkpoint_dir = checkpoint_path.parent

source_path = Path(previous["policy_source_path"])
backbone_assets = (
    ROOT.parent / "checkpoints" / "smolvlm_backbone_assets"
)

require(
    checkpoint_path.is_file() and not checkpoint_path.is_symlink(),
    "Checkpoint missing",
)
require(
    source_path.is_file() and not source_path.is_symlink(),
    "Installed policy source missing",
)
require(
    file_sha256(source_path) ==
    previous["policy_source_sha256"],
    "Installed policy source changed",
)

require(
    (checkpoint_dir / "config.json").is_file(),
    "Local SmolVLA configuration missing",
)

with checkpoint_path.open("rb") as stream:
    header_length = struct.unpack("<Q", stream.read(8))[0]

    require(
        2 <= header_length <= 32 * 1024 * 1024,
        "Invalid checkpoint header size",
    )

    raw_header = stream.read(header_length)

require(
    len(raw_header) == header_length,
    "Incomplete checkpoint header",
)

require(
    sha256(raw_header).hexdigest() ==
    previous["checkpoint_header"]["header_sha256"],
    "Checkpoint header fingerprint changed",
)

header = json.loads(raw_header.decode("utf-8"))

checkpoint_tensors = {
    name: value
    for name, value in header.items()
    if name != "__metadata__"
}

require(
    len(checkpoint_tensors) == 788,
    "Unexpected checkpoint tensor inventory",
)

model_config = json.loads(
    (checkpoint_dir / "config.json").read_text(encoding="utf-8")
)

backbone_config_present = (
    backbone_assets / "config.json"
).is_file()

print("Checkpoint:", checkpoint_path)
print("Checkpoint tensor entries:", len(checkpoint_tensors))
print("Installed policy:", source_path)
print("Original VLM identifier:", model_config["vlm_model_name"])
print("Local backbone assets:", backbone_assets)
print("Local backbone config.json exists:", backbone_config_present)
print("PASS: checkpoint header and source fingerprints retained")


section("2. INSPECT MODEL CONSTRUCTION PATH")

tree = ast.parse(
    source_path.read_text(encoding="utf-8")
)

policy_class = next(
    (
        item for item in tree.body
        if isinstance(item, ast.ClassDef)
        and item.name == "SmolVLAPolicy"
    ),
    None,
)

require(
    policy_class is not None,
    "SmolVLAPolicy definition missing",
)

constructor = next(
    (
        item for item in policy_class.body
        if isinstance(item, ast.FunctionDef)
        and item.name == "__init__"
    ),
    None,
)

require(
    constructor is not None,
    "SmolVLAPolicy constructor missing",
)

constructor_calls = sorted({
    ast.unparse(node.func)[:140]
    for node in ast.walk(constructor)
    if isinstance(node, ast.Call)
})

print("Policy constructor line:", constructor.lineno)
print("Constructor call expressions:")

for item in constructor_calls[:30]:
    print(" ", item)

print(
    "NOTE: constructor source inspection is not "
    "equivalent to successful model construction."
)


section("3. ATTEMPT REAL MODEL CONSTRUCTION ON META DEVICE")

child_code = r'''
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoint_dir = Path(sys.argv[2])
backbone_assets = Path(sys.argv[3])

sys.path.insert(0, str(root))

result = {
    "status": "NOT_ATTEMPTED",
    "config_loaded": False,
    "model_construction_succeeded": False,
    "state_dict_available": False,
    "state_dict_entries": 0,
    "state_dict_descriptors": {},
    "parameter_devices": {},
    "checkpoint_payload_loaded": False,
    "policy_forward_executed": False,
    "optimizer_steps": 0,
}

try:
    import torch
    from lerobot.policies.smolvla.configuration_smolvla import (
        SmolVLAConfig,
    )
    from lerobot.policies.smolvla.modeling_smolvla import (
        SmolVLAPolicy,
    )

    config = SmolVLAConfig.from_pretrained(
        str(checkpoint_dir)
    )
    result["config_loaded"] = True

    # Do not load the backbone's pretrained tensors.
    # Only construct an architecture if locally possible.
    config.load_vlm_weights = False
    config.device = "cpu"

    if (backbone_assets / "config.json").is_file():
        config.vlm_model_name = str(backbone_assets)
        result["vlm_config_source"] = "local_backbone_assets"
    else:
        result["vlm_config_source"] = "original_identifier_offline"

    result["pretrained_vlm_weight_loading_disabled"] = (
        config.load_vlm_weights is False
    )

    # Construct parameters on meta, not in RAM or CUDA.
    with torch.device("meta"):
        policy = SmolVLAPolicy(config)

    result["model_construction_succeeded"] = True

    state = policy.state_dict()
    descriptors = {}

    for name, tensor in state.items():
        descriptors[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
        }

    result["state_dict_available"] = True
    result["state_dict_entries"] = len(descriptors)
    result["state_dict_descriptors"] = descriptors

    devices = {}

    for entry in descriptors.values():
        device = entry["device"]
        devices[device] = devices.get(device, 0) + 1

    result["parameter_devices"] = devices
    result["status"] = "META_MODEL_CONSTRUCTION_PASSED"

except Exception as error:
    result["status"] = "META_MODEL_CONSTRUCTION_FAILED"
    result["error_type"] = type(error).__name__
    result["error_message"] = str(error)[:1200]

print("DAY36_META_RESULT=" + json.dumps(result))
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

meta = {}
child_stderr = ""
process_returncode = None

try:
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            child_code,
            str(ROOT),
            str(checkpoint_dir),
            str(backbone_assets),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )

    process_returncode = completed.returncode
    child_stderr = completed.stderr[-2000:]

    marker = "DAY36_META_RESULT="
    lines = [
        line[len(marker):]
        for line in completed.stdout.splitlines()
        if line.startswith(marker)
    ]

    if completed.returncode == 0 and len(lines) == 1:
        meta = json.loads(lines[0])
    else:
        meta = {
            "status": "META_DIAGNOSTIC_PROCESS_FAILED",
            "returncode": completed.returncode,
            "stdout_tail": completed.stdout[-600:],
            "stderr_tail": completed.stderr[-1200:],
            "model_construction_succeeded": False,
            "state_dict_available": False,
        }

except subprocess.TimeoutExpired:
    meta = {
        "status": "META_DIAGNOSTIC_TIMEOUT",
        "model_construction_succeeded": False,
        "state_dict_available": False,
        "timeout_seconds": 150,
    }

print("Meta construction status:", meta["status"])
print("Configuration loaded:", meta.get("config_loaded"))
print(
    "Model construction succeeded:",
    meta.get("model_construction_succeeded"),
)
print("Model state_dict available:", meta.get("state_dict_available"))

if meta.get("error_message"):
    print("Construction issue:", meta["error_message"])

if meta.get("stderr_tail"):
    print("Process diagnostic:", meta["stderr_tail"])

print(
    "NOTE: failed construction may reflect missing "
    "backbone configuration or unsupported meta operations."
)


section("4. COMPARE CHECKPOINT AND MODEL PARAMETER DESCRIPTORS")

compatibility = {
    "comparison_executed": False,
    "checkpoint_tensor_count": 788,
    "model_state_dict_count": None,
    "missing_checkpoint_keys": [],
    "unexpected_checkpoint_keys": [],
    "shape_mismatches": [],
    "dtype_differences": [],
    "all_keys_and_shapes_match": False,
    "full_checkpoint_load_verified": False,
}

if meta.get("state_dict_available") is True:
    state = meta["state_dict_descriptors"]

    ckpt_names = set(checkpoint_tensors)
    model_names = set(state)

    missing = sorted(model_names - ckpt_names)
    unexpected = sorted(ckpt_names - model_names)

    shape_mismatches = []
    dtype_differences = []

    for name in sorted(model_names & ckpt_names):
        model_shape = state[name]["shape"]
        checkpoint_shape = checkpoint_tensors[name]["shape"]

        if model_shape != checkpoint_shape:
            shape_mismatches.append({
                "name": name,
                "model_shape": model_shape,
                "checkpoint_shape": checkpoint_shape,
            })

        checkpoint_dtype = checkpoint_tensors[name]["dtype"]
        model_dtype = state[name]["dtype"]

        if checkpoint_dtype not in model_dtype.upper():
            dtype_differences.append({
                "name": name,
                "model_dtype": model_dtype,
                "checkpoint_dtype": checkpoint_dtype,
            })

    comparison_passed = not (
        missing or unexpected or shape_mismatches
    )

    compatibility = {
        "comparison_executed": True,
        "checkpoint_tensor_count": len(ckpt_names),
        "model_state_dict_count": len(model_names),
        "missing_checkpoint_keys": missing,
        "unexpected_checkpoint_keys": unexpected,
        "shape_mismatches": shape_mismatches,
        "dtype_differences": dtype_differences,
        "all_keys_and_shapes_match": comparison_passed,
        "full_checkpoint_load_verified": False,
    }

    print("Model state_dict entries:", len(model_names))
    print("Checkpoint entries:", len(ckpt_names))
    print("Model keys absent from checkpoint:", len(missing))
    print("Checkpoint keys absent from model:", len(unexpected))
    print("Key-matched shape mismatches:", len(shape_mismatches))
    print("Keys and shapes exactly match:", comparison_passed)

    for title, entries in (
        ("Missing keys", missing),
        ("Unexpected keys", unexpected),
    ):
        for item in entries[:12]:
            print(title + ":", item)

    for item in shape_mismatches[:12]:
        print("Shape mismatch:", item)

else:
    print("Full key/shape comparison: NOT EXECUTED")
    print("Reason: meta model state_dict unavailable")

print(
    "NOTE: BF16/F32 checkpoint-to-model dtype differences "
    "may be castable and are not by themselves loading failures."
)


section("5. RECORD SCIENTIFIC GATE DECISION")

print("Source and checkpoint header fingerprints: VERIFIED")
print(
    "Meta architecture construction:",
    meta["status"],
)
print(
    "Checkpoint keys/shapes compared:",
    compatibility["comparison_executed"],
)
print(
    "Keys and shapes match:",
    compatibility["all_keys_and_shapes_match"],
)

print("Checkpoint tensor payload loaded: NO")
print("Full checkpoint load verified: NO")
print("Full SmolVLA inference: NOT EXECUTED")
print("Robot action generation: NOT PERFORMED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Live causal availability: UNVERIFIED")
print("Global input enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED RESEARCH EVIDENCE")

report = {
    "research_day": 36,
    "block": 2,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "META_ARCHITECTURE_DIAGNOSTIC_COMPLETED",

    "checkpoint_path": str(checkpoint_path),
    "checkpoint_header_sha256":
        sha256(raw_header).hexdigest(),
    "checkpoint_tensor_count": 788,
    "installed_policy_source": str(source_path),
    "installed_policy_source_sha256":
        file_sha256(source_path),

    "original_vlm_identifier":
        model_config["vlm_model_name"],
    "local_backbone_config_present":
        backbone_config_present,
    "constructor_static_calls": constructor_calls,
    "meta_construction": meta,
    "compatibility_comparison": compatibility,

    "architecture_key_shape_compatibility_verified":
        compatibility["all_keys_and_shapes_match"],
    "full_checkpoint_load_compatibility_verified": False,
    "checkpoint_tensor_payload_loaded": False,
    "full_policy_inference_executed": False,
    "policy_actions_generated": False,

    "canonical_tokenizer_identity_verified": False,
    "complete_policy_input_schema_verified": False,
    "global_policy_input_enforcement_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "runtime_instruction_authenticated": False,
    "oracle_free_runtime_dataflow_verified": False,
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

output_path = ROOT / OUTPUT

with output_path.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")

require(
    status() == {"?? " + SCRIPT, "?? " + OUTPUT},
    "Unexpected repository modifications: "
    + repr(sorted(status())),
)

print("PASS: Block 2 diagnostic evidence saved")
print("PASS: original checkpoint untouched")
print("PASS: installed model source untouched")
print("PASS: no unrelated repository modifications")
print("PASS: no model weight payload loaded")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: optimizer steps remain ZERO")

section("DAY 36 BLOCK 2 DIAGNOSTIC COMPLETE")
