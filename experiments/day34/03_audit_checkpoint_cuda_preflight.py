"""Day 34 Block 3 — checkpoint and CUDA preflight.

Reads Safetensors headers, not tensor payloads.
Inspects local configs and static policy interfaces.
Tests small real LIBERO observation tensors on CUDA.

Never instantiates SmolVLA, loads model weights,
generates actions, enables reasoning injection,
creates an optimizer, or performs training.
"""

from pathlib import Path
from collections import Counter
from datetime import datetime
from hashlib import sha256
import ast
import json
import os
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BASELINE = "968dc1a"

SCRIPT = (
    "experiments/day34/"
    "03_audit_checkpoint_cuda_preflight.py"
)
EVIDENCE = (
    "outputs/day34/"
    "03_checkpoint_cuda_preflight.json"
)

MAX_HEADER = 32 * 1024 * 1024

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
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
    return set(
        subprocess.check_output(
            ["git", "status", "--porcelain",
             "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def section(name):
    print("\n" + "=" * 68)
    print(name)
    print("=" * 68)


def load_json(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1048576), b""):
            h.update(piece)
    return h.hexdigest()


def safetensors_header_audit(path):
    """Read metadata only; never materialize any weight tensor."""

    require(
        path.is_file() and not path.is_symlink(),
        "Invalid candidate checkpoint path: " + str(path),
    )

    file_size = path.stat().st_size

    require(file_size >= 10, "Safetensors candidate too small")

    with path.open("rb") as stream:
        length_bytes = stream.read(8)
        require(len(length_bytes) == 8, "Missing header length")

        header_length = struct.unpack(
            "<Q", length_bytes
        )[0]

        require(
            2 <= header_length <= MAX_HEADER,
            "Unexpected Safetensors header length",
        )
        require(
            header_length <= file_size - 8,
            "Header exceeds file size",
        )

        header_bytes = stream.read(header_length)

        require(
            len(header_bytes) == header_length,
            "Incomplete Safetensors header",
        )

    header = json.loads(header_bytes.decode("utf-8"))
    require(isinstance(header, dict), "Invalid header mapping")

    tensors = {
        name: entry
        for name, entry in header.items()
        if name != "__metadata__"
    }

    require(tensors, "No tensor records found in header")

    payload_size = file_size - 8 - header_length
    dtype_counts = Counter()
    prefix_counts = Counter()

    offset_ranges = []
    unsupported_dtypes = set()
    incompatible_shapes = 0

    for name, entry in tensors.items():
        require(
            isinstance(name, str)
            and isinstance(entry, dict),
            "Invalid tensor-header entry",
        )

        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")

        require(
            isinstance(dtype, str)
            and isinstance(shape, list)
            and all(
                type(size) is int and size >= 0
                for size in shape
            ),
            "Invalid dtype or tensor shape",
        )
        require(
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(type(v) is int for v in offsets),
            "Invalid tensor byte offsets",
        )

        begin, end = offsets
        require(
            0 <= begin <= end <= payload_size,
            "Tensor byte range exceeds payload",
        )

        dtype_counts[dtype] += 1
        prefix_counts[name.split(".")[0]] += 1
        offset_ranges.append((begin, end, name))

        expected_elements = 1
        for dimension in shape:
            expected_elements *= dimension

        if dtype in DTYPE_BYTES:
            expected_bytes = expected_elements * DTYPE_BYTES[dtype]
            if end - begin != expected_bytes:
                incompatible_shapes += 1
        else:
            unsupported_dtypes.add(dtype)

    sorted_ranges = sorted(offset_ranges)

    overlap_count = sum(
        current[0] < previous[1]
        for previous, current in zip(
            sorted_ranges,
            sorted_ranges[1:],
        )
    )

    require(
        overlap_count == 0,
        "Overlapping tensor payload ranges",
    )
    require(
        incompatible_shapes == 0,
        "Tensor shape/byte-size mismatch",
    )

    return {
        "file_size_bytes": file_size,
        "header_size_bytes": header_length,
        "header_sha256": sha256(header_bytes).hexdigest(),
        "tensor_count": len(tensors),
        "dtype_counts": dict(dtype_counts),
        "top_level_prefix_counts":
            dict(prefix_counts.most_common(15)),
        "unsupported_dtypes": sorted(unsupported_dtypes),
        "overlapping_byte_ranges": overlap_count,
        "shape_byte_mismatches": incompatible_shapes,
        "all_offsets_within_file": True,
        "tensor_payload_loaded": False,
        "checkpoint_model_compatibility_verified": False,
    }


section("DAY 34 BLOCK 3 — CHECKPOINT AND CUDA PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 34 Block 2 baseline",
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
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)
require(
    not (ROOT / EVIDENCE).exists(),
    "Refusing to overwrite previous research evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Block 2 closing commit verified")
print("PASS: repository synchronized")
print("PASS: only Block 3 audit script is untracked")


section("1. VERIFY PREVIOUS RESEARCH EVIDENCE")

b1 = load_json(
    "outputs/day34/01_smolvla_installation_audit.json"
)
b2 = load_json(
    "outputs/day34/02_smolvla_inference_requirements.json"
)
day33 = load_json(
    "outputs/day33/04_final_gate_review.json"
)

require(
    b1["status"] == "LOCAL_SMOLVLA_SOURCE_AUDIT_PASSED",
    "Block 1 audit incomplete",
)
require(
    b2["status"] ==
    "SMOLVLA_INFERENCE_REQUIREMENTS_AUDIT_PASSED",
    "Block 2 audit incomplete",
)
require(
    b2["offline_imports_successful"] == 4,
    "Offline import results incomplete",
)
require(
    b2["candidate_weight_file_count"] == 5,
    "Candidate checkpoint inventory incomplete",
)
require(
    day33["total_negative_tests_passed"] == 181,
    "Day 33 baseline mismatch",
)

for previous in (b1, b2, day33):
    require(
        previous["optimizer_steps"] == 0,
        "Previous optimizer steps must remain zero",
    )
    for gate in ("G5", "G6", "G7"):
        require(
            previous["gates"][gate] == "UNVERIFIED",
            "Previous research gate changed",
        )

print("PASS: Day 34 Blocks 1 and 2 evidence verified")
print("PASS: 4/4 offline SmolVLA imports recorded")
print("PASS: 5 candidate checkpoint files recorded")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("2. CHECK SAFETENSORS HEADERS WITHOUT LOADING WEIGHTS")

checkpoint_files = b2["candidate_weight_files"]
header_reports = {}

for label, metadata in checkpoint_files.items():
    path = Path(metadata["path"])

    require(
        path.is_file() and not path.is_symlink(),
        "Candidate file missing: " + label,
    )
    require(
        path.stat().st_size == metadata["size_bytes"],
        "Candidate checkpoint size changed: " + label,
    )

    print("\nCANDIDATE:", label)
    print("File size:", path.stat().st_size, "bytes")

    try:
        outcome = safetensors_header_audit(path)
        outcome["header_valid_in_tested_scope"] = True

        print("PASS: Safetensors header parses")
        print("Tensor entries:", outcome["tensor_count"])
        print("Header bytes:", outcome["header_size_bytes"])
        print("Tensor dtypes:", outcome["dtype_counts"])
        print(
            "Top-level tensor groups:",
            outcome["top_level_prefix_counts"],
        )

        if outcome["unsupported_dtypes"]:
            print(
                "NOTE: unsupported dtype sizes:",
                outcome["unsupported_dtypes"],
            )

    except (OSError, UnicodeError, ValueError,
            TypeError, RuntimeError) as error:
        outcome = {
            "header_valid_in_tested_scope": False,
            "error_type": type(error).__name__,
            "error_message": str(error)[:200],
            "tensor_payload_loaded": False,
            "checkpoint_model_compatibility_verified": False,
        }
        print("HEADER NOT VERIFIED:", outcome["error_message"])

    header_reports[label] = outcome

require(
    len(header_reports) == 5,
    "Header inventory incomplete",
)

print()
print(
    "NOTE: parsing Safetensors metadata does not "
    "validate the payload contents, training history, "
    "checkpoint completeness or model compatibility."
)


section("3. INSPECT LOCAL CHECKPOINT CONFIGURATION MANIFESTS")

checkpoint_root = Path(
    b2["candidate_checkpoint_directory"]
)

processor_root = Path(
    b2["candidate_cpu_processor_directory"]
)

config_reports = {}

for label, directory in (
    ("smolvla_checkpoint", checkpoint_root),
    ("cpu_processor", processor_root),
):
    require(
        directory.is_dir() and not directory.is_symlink(),
        "Candidate directory missing: " + label,
    )

    print("\nDIRECTORY:", label)

    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and not p.is_symlink()
    )

    print(
        "Immediate regular files:",
        [p.name for p in files[:35]],
    )

    configs = []

    for path in files:
        if path.suffix != ".json":
            continue
        if path.stat().st_size > 1024 * 1024:
            continue

        try:
            value = json.loads(
                path.read_text(encoding="utf-8")
            )
            if isinstance(value, dict):
                configs.append({
                    "filename": path.name,
                    "parsed": True,
                    "top_level_keys": sorted(value.keys())[:80],
                })
                print("PASS: configuration parses:", path.name)
                print(
                    "  Top-level keys:",
                    sorted(value.keys())[:30],
                )
        except (ValueError, UnicodeError, OSError):
            configs.append({
                "filename": path.name,
                "parsed": False,
            })
            print("Config not parsed:", path.name)

    config_reports[label] = {
        "immediate_file_names": [p.name for p in files],
        "json_configurations": configs,
    }

print(
    "NOTE: configuration keys were inspected, "
    "but processor execution is still unverified."
)


section("4. INSPECT POLICY BATCH ACCESS PATTERNS")

source_root = Path(b1["lerobot_source_root"])
source_details = b2["source_module_details"]

policy_path = (
    source_root /
    source_details["policy"]["relative_path"]
)

require(
    policy_path.is_file() and not policy_path.is_symlink(),
    "Installed policy source unavailable",
)
require(
    file_hash(policy_path) ==
    source_details["policy"]["sha256"],
    "Installed policy source fingerprint changed",
)

policy_tree = ast.parse(
    policy_path.read_text(encoding="utf-8")
)

classes = [
    node for node in policy_tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "SmolVLAPolicy"
]

require(len(classes) == 1, "Unexpected policy class inventory")

methods = {
    node.name: node
    for node in classes[0].body
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
}

batch_access = {}
relevant_methods = (
    "prepare_images",
    "prepare_state",
    "predict_action_chunk",
    "select_action",
    "forward",
)

for name in relevant_methods:
    require(name in methods, "Missing policy method: " + name)

    literal_keys = set()
    attribute_calls = set()

    for node in ast.walk(methods[name]):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "batch"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            literal_keys.add(node.slice.value)

        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
        ):
            attribute_calls.add(node.func.attr)

    batch_access[name] = {
        "direct_literal_batch_keys": sorted(literal_keys),
        "method_calls": sorted(attribute_calls),
    }

    print("\nMETHOD:", name)
    print("Direct literal batch keys:", sorted(literal_keys))
    print(
        "Relevant method calls:",
        sorted(
            attribute_calls.intersection({
                "prepare_images",
                "prepare_state",
                "predict_action_chunk",
                "select_action",
                "tokenize",
                "generate",
                "sample_actions",
            })
        ),
    )

print(
    "NOTE: static literal batch keys are not "
    "a complete validated input schema."
)


section("5. RUN SMALL CUDA MEMORY AND OBSERVATION PROBE")

import torch

require(
    torch.cuda.is_available(),
    "CUDA unavailable for preflight",
)

device = torch.device("cuda:0")
free_before, total_bytes = torch.cuda.mem_get_info(device)

print("GPU:", torch.cuda.get_device_name(device))
print("Total MiB:", round(total_bytes / 1048576))
print("Free MiB:", round(free_before / 1048576))

require(
    free_before > 128 * 1048576,
    "Insufficient memory for small observation probe",
)

from src.reasoning.bound_instruction_contract import (
    read_local_observation_instruction,
)
from src.reasoning.bound_instruction_tensor_boundary import (
    build_instruction_tensor_audit,
    verify_instruction_tensor_audit,
)

day31 = load_json(
    "outputs/day31/01_instruction_acquisition_audit.json"
)
day33_cuda = load_json(
    "outputs/day33/03_cuda_reasoning_feasibility.json"
)

record = read_local_observation_instruction(
    day31["source_task_file"],
    day31["source_episode"],
    day31["source_timestep"],
)

bundle = build_instruction_tensor_audit(record)
verification = verify_instruction_tensor_audit(bundle)

require(
    verification["record_to_tensor_continuity"] is True,
    "Real LIBERO tensor continuity failed",
)
require(
    verification["fresh_hdf5_tensor_continuity"] is True,
    "Fresh HDF5 reread continuity failed",
)
require(
    bundle.tensor_sha256 ==
    day33_cuda["policy_tensor_sha256"],
    "Policy tensor fingerprint mismatch",
)

observation_shapes = {}

with torch.inference_mode():
    for key, cpu_tensor in bundle.observations.items():
        gpu_tensor = cpu_tensor.detach().to(device)

        require(
            gpu_tensor.device.type == "cuda",
            "Tensor did not transfer to CUDA",
        )
        require(
            torch.equal(
                cpu_tensor.detach().cpu(),
                gpu_tensor.detach().cpu(),
            ),
            "Observation tensor values changed",
        )

        observation_shapes[key] = list(cpu_tensor.shape)

        del gpu_tensor

torch.cuda.synchronize()

free_after, _ = torch.cuda.mem_get_info(device)

for key, shape in observation_shapes.items():
    print("PASS: real CUDA observation:", key, shape)

print("Free MiB after probe:", round(free_after / 1048576))
print("PASS: observation tensor values preserved")

print(
    "NOTE: available VRAM and checkpoint file size "
    "do not establish that full inference will fit."
)


section("6. PRESERVE SCIENTIFIC RESTRICTIONS")

print("Safetensors header inspection: COMPLETED")
print("Checkpoint load compatibility: UNVERIFIED")
print("Checkpoint architecture compatibility: UNVERIFIED")
print("Processor execution: UNVERIFIED")
print("Validated full policy input schema: UNVERIFIED")
print("Full SmolVLA forward pass: NOT EXECUTED")
print("Policy action generation: NOT PERFORMED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Live causal availability: UNVERIFIED")
print("Oracle-free runtime data flow: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer created: NO")
print("Optimizer steps: ZERO")
print("Learned training: NOT PERFORMED")


section("7. SAVE STRUCTURED RESEARCH EVIDENCE")

evidence = {
    "research_day": 34,
    "block": 3,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "CHECKPOINT_CUDA_PREFLIGHT_AUDIT_COMPLETED",
    "checkpoint_header_reports": header_reports,
    "checkpoint_configuration_reports": config_reports,
    "policy_static_batch_access": batch_access,
    "cuda_gpu_name": torch.cuda.get_device_name(device),
    "cuda_total_memory_bytes": total_bytes,
    "cuda_free_memory_before_probe_bytes": free_before,
    "cuda_free_memory_after_probe_bytes": free_after,
    "real_libero_observation_shapes": observation_shapes,
    "real_libero_tensor_continuity_verified": True,
    "no_checkpoint_tensor_payloads_loaded": True,
    "checkpoint_load_compatibility_verified": False,
    "checkpoint_architecture_compatibility_verified": False,
    "processor_execution_verified": False,
    "full_policy_input_schema_verified": False,
    "full_smolvla_forward_executed": False,
    "policy_actions_generated": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_availability_verified": False,
    "oracle_free_runtime_dataflow_verified": False,
    "runtime_instruction_authenticated": False,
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

path = ROOT / EVIDENCE
path.parent.mkdir(parents=True, exist_ok=True)

with path.open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + SCRIPT,
        "?? " + EVIDENCE,
    },
    "Unexpected repository changes after preflight",
)

print("PASS: structured Block 3 evidence saved")
print("PASS: exactly two experimental artifacts")
print("PASS: no unrelated source changes")


section("DAY 34 BLOCK 3 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: PREFLIGHT AUDITED; GIT CLOSURE PENDING")
print("Block 4: PENDING")
print("Checkpoint header audit: COMPLETED")
print("Real LIBERO CUDA observation continuity: PASSED")
print("Checkpoint loading: NOT PERFORMED")
print("Full SmolVLA inference: NOT EXECUTED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 34 BLOCK 3 PREFLIGHT COMPLETE")
