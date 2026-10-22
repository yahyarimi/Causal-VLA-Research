"""Day 35 Block 1 — static SmolVLA checkpoint architecture audit.

Research objectives:
1. Verify Day 34 closing evidence and source continuity.
2. Inspect all checkpoint tensor names, shapes and dtypes.
3. Compare checkpoint metadata with local configuration.
4. Identify projection-layer and backbone naming patterns.
5. Review architecture compatibility indicators.
6. Preserve all research authorization restrictions.

Safetensors HEADER ONLY. No tensor payload loading,
model instantiation, downloads, model forward pass,
reasoning injection, optimizer or training.
"""

from pathlib import Path
from collections import Counter
from datetime import datetime
from hashlib import sha256
import ast
import json
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASELINE = "1fcbaa5"

SCRIPT = (
    "experiments/day35/"
    "01_audit_checkpoint_architecture.py"
)

EVIDENCE = (
    "outputs/day35/"
    "01_checkpoint_architecture_audit.json"
)

MAX_HEADER_BYTES = 32 * 1024 * 1024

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

ARCHITECTURE_MARKERS = {
    "state_projection": (
        "state_proj",
        "state_projection",
    ),
    "action_input_projection": (
        "action_in_proj",
        "action_input_proj",
    ),
    "action_output_projection": (
        "action_out_proj",
        "action_output_proj",
    ),
    "action_time_projection": (
        "action_time_mlp",
        "time_embedding",
    ),
    "vision_encoder": (
        "vision_model",
        "vision_encoder",
        "siglip",
    ),
    "language_backbone": (
        "language_model",
        "text_model",
        "vlm",
    ),
    "action_expert": (
        "expert",
        "action_expert",
    ),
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


def git_status():
    return set(
        subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing research evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def file_digest(path):
    h = sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def section(name):
    print("\n" + "=" * 68)
    print(name)
    print("=" * 68)


def read_safetensors_header(path):
    """Read and validate tensor descriptors, not payloads."""

    require(
        path.is_file() and not path.is_symlink(),
        "Checkpoint file unavailable",
    )

    file_size = path.stat().st_size

    with path.open("rb") as stream:
        length_bytes = stream.read(8)

        require(
            len(length_bytes) == 8,
            "Safetensors header length missing",
        )

        header_length = struct.unpack(
            "<Q", length_bytes
        )[0]

        require(
            2 <= header_length <= MAX_HEADER_BYTES,
            "Unexpected Safetensors header size",
        )

        require(
            header_length <= file_size - 8,
            "Header extends beyond file",
        )

        raw_header = stream.read(header_length)

        require(
            len(raw_header) == header_length,
            "Incomplete Safetensors header",
        )

    decoded = json.loads(
        raw_header.decode("utf-8")
    )

    require(
        isinstance(decoded, dict),
        "Expected Safetensors header mapping",
    )

    return (
        decoded,
        {
            "file_size_bytes": file_size,
            "header_size_bytes": header_length,
            "header_sha256": sha256(
                raw_header
            ).hexdigest(),
            "tensor_payload_loaded": False,
        },
    )


def review_tensor_descriptors(header, file_size, header_length):
    tensors = {
        name: entry
        for name, entry in header.items()
        if name != "__metadata__"
    }

    require(
        len(tensors) > 0,
        "Checkpoint contains no tensor descriptors",
    )

    payload_size = file_size - header_length - 8

    descriptors = []
    intervals = []
    dtypes = Counter()
    prefixes = Counter()
    invalid_size_count = 0
    unsupported_dtypes = set()
    total_elements = 0
    declared_tensor_bytes = 0

    for name, entry in sorted(tensors.items()):
        require(
            isinstance(name, str)
            and isinstance(entry, dict),
            "Malformed tensor descriptor",
        )

        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")

        require(
            isinstance(dtype, str),
            "Missing tensor dtype",
        )

        require(
            isinstance(shape, list)
            and all(
                type(dim) is int and dim >= 0
                for dim in shape
            ),
            "Invalid tensor shape",
        )

        require(
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(type(value) is int for value in offsets),
            "Invalid tensor byte offsets",
        )

        begin, end = offsets

        require(
            0 <= begin <= end <= payload_size,
            "Tensor byte range outside payload",
        )

        elements = 1

        for dim in shape:
            elements *= dim

        total_elements += elements
        declared_tensor_bytes += end - begin

        if dtype in DTYPE_BYTES:
            expected_bytes = (
                elements * DTYPE_BYTES[dtype]
            )

            if expected_bytes != end - begin:
                invalid_size_count += 1
        else:
            unsupported_dtypes.add(dtype)

        dtypes[dtype] += 1

        prefix = name.split(".")[0]
        prefixes[prefix] += 1

        intervals.append((begin, end, name))

        descriptors.append({
            "name": name,
            "shape": shape,
            "dtype": dtype,
            "data_offsets": [begin, end],
            "elements": elements,
        })

    intervals.sort()

    overlapping = sum(
        current[0] < previous[1]
        for previous, current in zip(
            intervals,
            intervals[1:],
        )
    )

    require(
        overlapping == 0,
        "Checkpoint contains overlapping tensor ranges",
    )

    require(
        invalid_size_count == 0,
        "Checkpoint tensor byte-size inconsistencies",
    )

    return descriptors, {
        "tensor_count": len(descriptors),
        "dtype_counts": dict(dtypes),
        "prefix_counts": dict(prefixes),
        "total_declared_elements": total_elements,
        "declared_tensor_bytes": declared_tensor_bytes,
        "payload_size_bytes": payload_size,
        "overlapping_ranges": overlapping,
        "shape_size_mismatches": invalid_size_count,
        "unsupported_dtype_byte_sizes":
            sorted(unsupported_dtypes),
    }


section("DAY 35 BLOCK 1 — CHECKPOINT ARCHITECTURE AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 34 closing commit",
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
    git_status() == {"?? " + SCRIPT},
    "Unexpected working-tree changes: "
    + repr(sorted(git_status())),
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

require(
    not (ROOT / EVIDENCE).exists(),
    "Refusing to overwrite existing Day 35 evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(
        encoding="utf-8"
    )
)

print("PASS: Day 34 closing commit verified")
print("PASS: repository synchronized")
print("PASS: only Day 35 Block 1 script is untracked")


section("1. VERIFY DAY 34 RESEARCH EVIDENCE")

day34 = load_json(
    "outputs/day34/04_final_gate_review.json"
)

block2 = load_json(
    "outputs/day34/02_smolvla_inference_requirements.json"
)

block3 = load_json(
    "outputs/day34/03_checkpoint_cuda_preflight.json"
)

require(
    day34["status"] ==
    "DAY34_EVIDENCE_REVIEW_PASSED",
    "Day 34 research evidence incomplete",
)

require(
    day34["completed_blocks"] == [1, 2, 3, 4],
    "Day 34 blocks not closed",
)

require(
    day34["offline_imports_successful"] == 4,
    "Previous offline imports incomplete",
)

require(
    day34["safetensors_headers_parsed"] == 5,
    "Previous Safetensors verification incomplete",
)

require(
    day34["main_model_tensor_entries"] == 788,
    "Previous tensor inventory mismatch",
)

require(
    day34["checkpoint_tensor_payloads_loaded"] is False,
    "Unexpected previous checkpoint loading",
)

for gate in ("G5", "G6", "G7"):
    require(
        day34["gates"][gate] == "UNVERIFIED",
        "Prior gate unexpectedly promoted",
    )

require(
    day34["training_readiness"] is False,
    "Training readiness unexpectedly enabled",
)

require(
    day34["optimizer_steps"] == 0,
    "Unexpected previous optimizer steps",
)

print("PASS: Day 34 final gate review verified")
print("PASS: four offline imports recorded")
print("PASS: five Safetensors header results recorded")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("2. LOCATE VERIFIED LOCAL CHECKPOINT")

checkpoint_path = Path(
    block2["candidate_weight_files"][
        "smolvla_model"
    ]["path"]
)

require(
    checkpoint_path.is_file()
    and not checkpoint_path.is_symlink(),
    "Local model checkpoint missing",
)

require(
    checkpoint_path.stat().st_size ==
    day34["main_model_file_size_bytes"],
    "Checkpoint file size changed",
)

config_path = checkpoint_path.parent / "config.json"

require(
    config_path.is_file()
    and not config_path.is_symlink(),
    "Local model configuration missing",
)

print("Checkpoint:", checkpoint_path)
print("Checkpoint bytes:", checkpoint_path.stat().st_size)
print("Configuration:", config_path)


section("3. REVALIDATE COMPLETE CHECKPOINT HEADER")

header, header_info = read_safetensors_header(
    checkpoint_path
)

require(
    header_info["header_sha256"] ==
    day34["main_model_header_sha256"],
    "Main checkpoint header fingerprint changed",
)

descriptors, tensor_summary = (
    review_tensor_descriptors(
        header,
        header_info["file_size_bytes"],
        header_info["header_size_bytes"],
    )
)

require(
    tensor_summary["tensor_count"] == 788,
    "Checkpoint tensor count mismatch",
)

require(
    tensor_summary["dtype_counts"] ==
    {"F32": 42, "BF16": 746},
    "Checkpoint dtype inventory mismatch",
)

print("PASS: original checkpoint header hash preserved")
print("PASS: 788 tensor entries independently reviewed")
print("PASS: all declared tensor byte ranges checked")
print("PASS: no overlapping tensor byte ranges")
print("PASS: no recognized shape/size mismatches")

print(
    "Declared tensor elements:",
    tensor_summary["total_declared_elements"],
)

print(
    "Declared tensor bytes:",
    tensor_summary["declared_tensor_bytes"],
)

print(
    "Payload bytes:",
    tensor_summary["payload_size_bytes"],
)

print(
    "Dtype distribution:",
    tensor_summary["dtype_counts"],
)

print(
    "Top-level naming distribution:",
    tensor_summary["prefix_counts"],
)


section("4. INSPECT CHECKPOINT PARAMETER NAMES")

name_groups = Counter()

for entry in descriptors:
    parts = entry["name"].split(".")

    group = ".".join(parts[:3])

    name_groups[group] += 1

print("Common three-level tensor-name groups:")

for name, count in name_groups.most_common(20):
    print(" ", name, ":", count)

print("\nFirst 15 tensor descriptors:")

for entry in descriptors[:15]:
    print(
        " ",
        entry["name"],
        "| shape:",
        entry["shape"],
        "| dtype:",
        entry["dtype"],
    )

print(
    "\nNOTE: tensor naming patterns support static "
    "inspection, not proven architecture compatibility."
)


section("5. IDENTIFY PROJECTION AND BACKBONE TENSORS")

architecture_inventory = {}

for label, patterns in ARCHITECTURE_MARKERS.items():
    matches = [
        item
        for item in descriptors
        if any(
            pattern in item["name"].lower()
            for pattern in patterns
        )
    ]

    architecture_inventory[label] = {
        "count": len(matches),
        "examples": [
            {
                "name": item["name"],
                "shape": item["shape"],
                "dtype": item["dtype"],
            }
            for item in matches[:8]
        ],
    }

    print("\nGROUP:", label)
    print("Matching tensors:", len(matches))

    for item in matches[:5]:
        print(
            " ",
            item["name"],
            "|",
            item["shape"],
            "|",
            item["dtype"],
        )

print(
    "\nNOTE: zero pattern matches do not prove "
    "that an architectural component is absent."
)


section("6. EXAMINE ACTUAL LOCAL MODEL CONFIGURATION")

config = json.loads(
    config_path.read_text(encoding="utf-8")
)

require(
    isinstance(config, dict),
    "Expected configuration JSON mapping",
)

relevant_fields = (
    "type",
    "device",
    "n_obs_steps",
    "chunk_size",
    "n_action_steps",
    "max_state_dim",
    "max_action_dim",
    "num_steps",
    "vlm_model_name",
    "load_vlm_weights",
    "num_expert_layers",
    "num_vlm_layers",
    "expert_width_multiplier",
    "tokenizer_max_length",
    "resize_imgs_with_padding",
    "input_features",
    "output_features",
)

config_excerpt = {
    key: config[key]
    for key in relevant_fields
    if key in config
}

for name, value in config_excerpt.items():
    text = json.dumps(
        value,
        ensure_ascii=False,
        default=str,
    )

    if len(text) > 750:
        text = text[:750] + "... [truncated]"

    print("CONFIG:", name, "=", text)

print(
    "PASS: local model configuration parses"
)


section("7. COMPARE RECORDED LIBERO OBSERVATION SHAPES")

recorded_shapes = day34[
    "real_libero_observation_shapes"
]

require(
    recorded_shapes == {
        "observation.images.image": [1, 3, 256, 256],
        "observation.images.image2": [1, 3, 256, 256],
        "observation.state": [1, 8],
    },
    "Unexpected previous real observation shapes",
)

for name, shape in recorded_shapes.items():
    print("RECORDED INPUT:", name, shape)

input_features = config.get("input_features")
output_features = config.get("output_features")

input_feature_names = (
    sorted(input_features)
    if isinstance(input_features, dict)
    else []
)

output_feature_names = (
    sorted(output_features)
    if isinstance(output_features, dict)
    else []
)

print("Configured input feature names:", input_feature_names)
print("Configured output feature names:", output_feature_names)

state_size = recorded_shapes["observation.state"][-1]
max_state_dim = config.get("max_state_dim")

state_dimension_capacity_indicated = (
    type(max_state_dim) is int
    and max_state_dim >= state_size
)

print("Real state dimension:", state_size)
print("Configured max_state_dim:", max_state_dim)

print(
    "State dimension within declared maximum:",
    state_dimension_capacity_indicated,
)

print(
    "NOTE: sufficient dimension capacity does not "
    "verify observation feature mapping or semantics."
)


section("8. INSPECT MODEL SOURCE EXPECTATIONS")

source_root = Path(
    day34["lerobot_source_root"]
)

policy_relative = block2[
    "source_module_details"
]["policy"]["relative_path"]

policy_path = source_root / policy_relative

require(
    policy_path.is_file()
    and not policy_path.is_symlink(),
    "Installed model source missing",
)

require(
    file_digest(policy_path) ==
    block2["source_module_details"]["policy"]["sha256"],
    "Installed policy source fingerprint changed",
)

source_text = policy_path.read_text(
    encoding="utf-8"
)

tree = ast.parse(source_text)

policy_classes = [
    node
    for node in tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "SmolVLAPolicy"
]

require(
    len(policy_classes) == 1,
    "SmolVLAPolicy source definition not unique",
)

methods = {
    node.name: node
    for node in policy_classes[0].body
    if isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef),
    )
}

required_methods = {
    "__init__",
    "prepare_images",
    "prepare_state",
    "forward",
    "predict_action_chunk",
    "select_action",
}

require(
    required_methods.issubset(methods),
    "Required model methods not defined",
)

projection_keywords = (
    "state_proj",
    "action_in_proj",
    "action_out_proj",
    "action_time_mlp",
)

source_projection_mentions = {}

for name in projection_keywords:
    source_projection_mentions[name] = (
        name in source_text
    )

    print(
        "SOURCE PROJECTION IDENTIFIER:",
        name,
        "| present:",
        source_projection_mentions[name],
    )

print("PASS: current installed model source fingerprint verified")
print("PASS: policy inference method definitions present")

print(
    "NOTE: static source inspection is not a model "
    "state_dict compatibility test."
)


section("9. RECORD ARCHITECTURE COMPATIBILITY LIMITATIONS")

print("Checkpoint header integrity: VERIFIED IN TESTED SCOPE")
print("Checkpoint key inventory: INSPECTED")
print("Local model configuration: INSPECTED")
print("Model source fingerprint: VERIFIED")
print("Static projection naming patterns: INSPECTED")
print("Checkpoint-to-model key/shape matching: NOT EXECUTED")
print("Model state_dict construction: NOT PERFORMED")
print("Checkpoint payload loading: NOT PERFORMED")
print("Processor execution: NOT PERFORMED")
print("Full SmolVLA inference: NOT EXECUTED")
print("Policy action generation: NOT PERFORMED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Live causal input availability: UNVERIFIED")
print("Oracle-free inference data flow: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("10. SAVE STRUCTURED RESEARCH EVIDENCE")

report = {
    "research_day": 35,
    "block": 1,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "CHECKPOINT_ARCHITECTURE_METADATA_AUDIT_PASSED",

    "checkpoint_path": str(checkpoint_path),
    "checkpoint_config_path": str(config_path),
    "checkpoint_header": header_info,
    "checkpoint_tensor_summary": tensor_summary,
    "checkpoint_tensor_descriptors": descriptors,
    "checkpoint_name_group_counts":
        dict(name_groups),
    "architecture_pattern_inventory":
        architecture_inventory,

    "configuration_excerpt": config_excerpt,
    "configuration_sha256": file_digest(config_path),

    "recorded_libero_observation_shapes":
        recorded_shapes,
    "configured_input_feature_names":
        input_feature_names,
    "configured_output_feature_names":
        output_feature_names,
    "state_dimension_capacity_indicated":
        state_dimension_capacity_indicated,

    "policy_source_path": str(policy_path),
    "policy_source_sha256": file_digest(policy_path),
    "source_projection_identifier_presence":
        source_projection_mentions,
    "required_policy_methods_present": True,

    "header_integrity_tested": True,
    "tensor_names_shapes_dtypes_inspected": True,
    "local_configuration_inspected": True,
    "checkpoint_payload_loaded": False,
    "model_constructed": False,
    "model_state_dict_matched": False,
    "checkpoint_architecture_compatibility_verified":
        False,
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

evidence_path = ROOT / EVIDENCE
evidence_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with evidence_path.open("x", encoding="utf-8") as stream:
    json.dump(
        report,
        stream,
        indent=2,
        ensure_ascii=False,
    )
    stream.write("\n")

require(
    git_status() == {
        "?? " + SCRIPT,
        "?? " + EVIDENCE,
    },
    "Unexpected repository changes after audit: "
    + repr(sorted(git_status())),
)

print("PASS: Block 1 structured evidence saved")
print("PASS: exactly two experimental artifacts")
print("PASS: no unrelated repository modifications")


section("DAY 35 BLOCK 1 RESEARCH STATUS")

print("Block 1: AUDITED; GIT CLOSURE PENDING")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")

print("Checkpoint tensor entries:", len(descriptors))
print("Tensor metadata inspection: COMPLETE")
print("State dimension within declared maximum:",
      state_dimension_capacity_indicated)

print("Checkpoint architecture compatibility: UNVERIFIED")
print("Checkpoint payload loaded: NO")
print("Processor execution: NOT PERFORMED")
print("Full SmolVLA inference: NOT EXECUTED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 35 BLOCK 1 AUDIT COMPLETE")
