"""Day 35 Block 1 — checkpoint architecture evidence closure.

Revalidates the original metadata experiment, writes a research
note, then commits and pushes exactly four approved artifacts.

No model construction, weight loading, inference, training,
optimizer, or adapter conditioning.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "1fcbaa5"

EXPERIMENT = "experiments/day35/01_audit_checkpoint_architecture.py"
CLOSURE = "experiments/day35/01_close_checkpoint_architecture.py"
EVIDENCE = "outputs/day35/01_checkpoint_architecture_audit.json"
NOTE = "notes/day35_block1_checkpoint_architecture.md"

ARTIFACTS = {EXPERIMENT, CLOSURE, EVIDENCE, NOTE}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def run_git(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
    )


def status():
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


def read_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def digest(path):
    h = sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 35 BLOCK 1 — RESEARCH EVIDENCE CLOSURE")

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
    git("config", "user.email") ==
    "yahyarimi01@gmail.com",
    "Unexpected Git author",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

expected_initial = {
    "?? " + EXPERIMENT,
    "?? " + CLOSURE,
    "?? " + EVIDENCE,
}

require(
    status() == expected_initial,
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)

require(
    not (ROOT / NOTE).exists(),
    "Refusing to overwrite existing note",
)

for relative in (EXPERIMENT, CLOSURE):
    ast.parse(
        (ROOT / relative).read_text(encoding="utf-8")
    )

print("PASS: Day 34 closing commit verified")
print("PASS: repository synchronized")
print("PASS: Git author verified")
print("PASS: experiment and closure scripts parse")
print("PASS: no unrelated repository modifications")


section("1. VERIFY DAY 34 FINAL BASELINE")

day34 = read_json(
    "outputs/day34/04_final_gate_review.json"
)

previous = read_json(
    "outputs/day34/03_checkpoint_cuda_preflight.json"
)

require(
    day34["status"] == "DAY34_EVIDENCE_REVIEW_PASSED",
    "Day 34 research evidence incomplete",
)

require(
    day34["completed_blocks"] == [1, 2, 3, 4],
    "Day 34 blocks not closed",
)

require(
    day34["main_model_tensor_entries"] == 788,
    "Previous tensor count mismatch",
)

require(
    day34["optimizer_steps"] == 0,
    "Unexpected previous optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        day34["gates"][gate] == "UNVERIFIED",
        "Prior gate unexpectedly promoted",
    )

print("PASS: Day 34 evidence verified")
print("PASS: previous model-header inventory verified")
print("PASS: previous scientific restrictions preserved")


section("2. VERIFY DAY 35 EXPERIMENT EVIDENCE")

report = read_json(EVIDENCE)

require(
    report["research_day"] == 35
    and report["block"] == 1,
    "Incorrect research block",
)

require(
    report["baseline_commit"] == BASELINE,
    "Unexpected experiment baseline",
)

require(
    report["status"] ==
    "CHECKPOINT_ARCHITECTURE_METADATA_AUDIT_PASSED",
    "Experiment did not record success",
)

timestamp = datetime.fromisoformat(
    report["execution_recorded_at"]
)

require(
    timestamp.tzinfo is not None,
    "Experiment timestamp lacks timezone",
)

require(
    report["header_integrity_tested"] is True
    and report["tensor_names_shapes_dtypes_inspected"] is True
    and report["local_configuration_inspected"] is True,
    "Metadata verification incomplete",
)

print("PASS: original experiment timestamp preserved")
print("PASS: metadata audit status verified")


section("3. VERIFY CHECKPOINT HEADER CONTINUITY")

header = report["checkpoint_header"]
summary = report["checkpoint_tensor_summary"]
descriptors = report["checkpoint_tensor_descriptors"]

require(
    header["file_size_bytes"] == 1218047032,
    "Unexpected checkpoint size",
)

require(
    header["header_sha256"] ==
    day34["main_model_header_sha256"],
    "Checkpoint header fingerprint mismatch",
)

require(
    header["tensor_payload_loaded"] is False,
    "Checkpoint payload unexpectedly loaded",
)

require(
    summary["tensor_count"] == 788
    and len(descriptors) == 788,
    "Tensor descriptor inventory mismatch",
)

require(
    summary["dtype_counts"] ==
    {"F32": 42, "BF16": 746},
    "Checkpoint dtype counts mismatch",
)

require(
    summary["total_declared_elements"] == 604934176,
    "Declared tensor element count mismatch",
)

require(
    summary["declared_tensor_bytes"] == 1217932096,
    "Declared tensor byte count mismatch",
)

require(
    summary["payload_size_bytes"] == 1217932096,
    "Checkpoint payload size mismatch",
)

require(
    summary["overlapping_ranges"] == 0
    and summary["shape_size_mismatches"] == 0,
    "Tensor header contains structural inconsistencies",
)

names = [item["name"] for item in descriptors]

require(
    len(set(names)) == 788,
    "Duplicate tensor descriptor names",
)

actual_dtypes = {}

for item in descriptors:
    dtype = item["dtype"]
    actual_dtypes[dtype] = actual_dtypes.get(dtype, 0) + 1

require(
    actual_dtypes == summary["dtype_counts"],
    "Descriptor dtype inventory inconsistent",
)

print("PASS: checkpoint header SHA-256 continuity")
print("PASS: 788 unique tensor names")
print("PASS: 604,934,176 declared tensor elements")
print("PASS: 746 BF16 and 42 F32 entries")
print("PASS: no reported overlapping tensor ranges")
print("PASS: no reported recognized byte-size mismatches")


section("4. VERIFY PROJECTION TENSOR SHAPES")

lookup = {
    item["name"]: item
    for item in descriptors
}

expected_shapes = {
    "model.state_proj.weight": [960, 32],
    "model.state_proj.bias": [960],
    "model.action_in_proj.weight": [480, 32],
    "model.action_in_proj.bias": [480],
    "model.action_out_proj.weight": [32, 480],
    "model.action_out_proj.bias": [32],
    "model.action_time_mlp_in.weight": [480, 960],
    "model.action_time_mlp_out.weight": [480, 480],
}

for name, expected_shape in expected_shapes.items():
    require(
        name in lookup,
        "Missing projection tensor: " + name,
    )

    require(
        lookup[name]["shape"] == expected_shape,
        "Projection shape mismatch: " + name,
    )

    require(
        lookup[name]["dtype"] == "F32",
        "Projection dtype mismatch: " + name,
    )

    print("PASS:", name, expected_shape)

print("PASS: eight checkpoint projection tensor descriptors")


section("5. VERIFY CONFIGURATION AND REAL LIBERO INPUTS")

config = report["configuration_excerpt"]

require(
    config["type"] == "smolvla",
    "Unexpected checkpoint configuration type",
)

require(
    config["max_state_dim"] == 32
    and config["max_action_dim"] == 32,
    "Unexpected internal state/action dimensions",
)

require(
    config["chunk_size"] == 50
    and config["n_action_steps"] == 1,
    "Unexpected action-chunk configuration",
)

require(
    config["num_steps"] == 10,
    "Unexpected action sampling step count",
)

require(
    config["output_features"]["action"]["shape"] == [7],
    "Unexpected configured action feature shape",
)

expected_inputs = {
    "observation.images.image": [3, 256, 256],
    "observation.images.image2": [3, 256, 256],
    "observation.state": [8],
}

input_features = config["input_features"]

require(
    set(input_features) == set(expected_inputs),
    "Checkpoint input feature names mismatch",
)

for name, shape in expected_inputs.items():
    require(
        input_features[name]["shape"] == shape,
        "Checkpoint input feature shape mismatch: " + name,
    )

expected_recorded = {
    name: [1, *shape]
    for name, shape in expected_inputs.items()
}

require(
    report["recorded_libero_observation_shapes"] ==
    expected_recorded,
    "Recorded observation features differ from config",
)

require(
    report["state_dimension_capacity_indicated"] is True,
    "Real state exceeds configured maximum",
)

print("PASS: checkpoint configuration type")
print("PASS: configured 32-dimensional projection capacity")
print("PASS: real 8-dimensional robot-state feature")
print("PASS: two configured 256x256 RGB image features")
print("PASS: configured 7-dimensional action feature")
print("PASS: recorded LIBERO shapes match config declarations")

print(
    "NOTE: these checks do not establish processor "
    "execution or complete runtime input validity."
)


section("6. VERIFY ARCHITECTURE EVIDENCE LIMITATIONS")

require(
    report["required_policy_methods_present"] is True,
    "Policy method inventory incomplete",
)

for field in (
    "checkpoint_payload_loaded",
    "model_constructed",
    "model_state_dict_matched",
    "checkpoint_architecture_compatibility_verified",
    "processor_execution_verified",
    "full_policy_input_schema_verified",
    "full_smolvla_forward_executed",
    "policy_actions_generated",
    "non_oracle_reasoning_generator_verified",
    "live_causal_availability_verified",
    "oracle_free_runtime_dataflow_verified",
    "runtime_instruction_authenticated",
    "global_adapter_enforcement_verified",
    "adapter_conditioning_authorized",
    "optimizer_created",
    "training_performed",
    "training_readiness",
):
    require(
        report[field] is False,
        "Unsupported scientific claim: " + field,
    )

require(
    report["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        report["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: checkpoint payload NOT LOADED")
print("PASS: model NOT CONSTRUCTED")
print("PASS: state_dict compatibility UNVERIFIED")
print("PASS: processor execution UNVERIFIED")
print("PASS: full SmolVLA inference UNVERIFIED")
print("PASS: non-oracle generator UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("7. VERIFY ORIGINAL FILES HAVE NOT CHANGED")

checkpoint_path = Path(report["checkpoint_path"])
config_path = Path(report["checkpoint_config_path"])
policy_path = Path(report["policy_source_path"])

for path in (checkpoint_path, config_path, policy_path):
    require(
        path.is_file() and not path.is_symlink(),
        "Previously inspected file unavailable: " + str(path),
    )

require(
    checkpoint_path.stat().st_size ==
    header["file_size_bytes"],
    "Checkpoint file size changed",
)

require(
    digest(config_path) == report["configuration_sha256"],
    "Local model configuration changed",
)

require(
    digest(policy_path) == report["policy_source_sha256"],
    "Installed policy implementation changed",
)

print("PASS: checkpoint file size retained")
print("PASS: configuration fingerprint retained")
print("PASS: installed policy source fingerprint retained")


section("8. CREATE BLOCK 1 RESEARCH NOTE")

note = f"""# Day 35 Block 1 — SmolVLA Checkpoint Architecture Audit

**Experiment recorded:** {report['execution_recorded_at']}

**Starting commit:** `{BASELINE}`

## Research Objective

Inspect the local SmolVLA checkpoint's tensor
names, shapes, dtypes and architecture indicators.

Compare them with the recorded model configuration
and real LIBERO observation feature declarations,
without loading model weights.

## Checkpoint Findings

- Main checkpoint: `{checkpoint_path}`
- Checkpoint size: **1,218,047,032 bytes**
- Header tensor entries: **788**
- Declared tensor elements: **604,934,176**
- BF16 tensor entries: **746**
- F32 tensor entries: **42**
- Declared payload size: **1,217,932,096 bytes**

The inspected header had no overlapping tensor
ranges or recognized shape/byte-size inconsistencies.

The header fingerprint matches the previously
recorded Day 34 evidence.

## Architecture Indicators

The checkpoint includes these projection weights:

| Parameter | Shape |
|---|---|
| `model.state_proj.weight` | `[960, 32]` |
| `model.action_in_proj.weight` | `[480, 32]` |
| `model.action_out_proj.weight` | `[32, 480]` |
| `model.action_time_mlp_in.weight` | `[480, 960]` |
| `model.action_time_mlp_out.weight` | `[480, 480]` |

The checkpoint also includes VLM and action-expert
parameter groups. Static name-pattern categories
may overlap and must not be added together as
independent component counts.

## Configuration and LIBERO Inputs

The local configuration declares:

- Policy type: `smolvla`
- Observation steps: `{config['n_obs_steps']}`
- Action chunk size: `50`
- Number of action steps: `1`
- Action-sampling steps: `10`
- Maximum state dimension: `32`
- Maximum action dimension: `32`
- Actual input-state shape: `[8]`
- Output action shape: `[7]`
- Two image inputs, each `[3, 256, 256]`

The recorded LIBERO observation names and shapes
match these configuration declarations.

The actual 8-dimensional robot state must be
prepared appropriately for the 32-dimensional
state-projection input. Successful padding and
runtime feature mapping remain unverified.

## Scientific Interpretation

This experiment supports internal checkpoint
metadata consistency and declared input-shape
compatibility.

**It does not establish full checkpoint-to-model
architecture compatibility.**

The policy has not been constructed, and its
`state_dict` has not been compared with the
checkpoint's complete parameter mapping.

No checkpoint tensor payload was loaded.

No processor or policy forward execution occurred.

No robotic actions or non-oracle reasoning
predictions were generated.

## Gate Status

- Checkpoint header consistency: **TESTED**
- Tensor metadata inspection: **COMPLETED**
- Configuration and recorded feature-shape match: **TESTED**
- Model `state_dict` compatibility: **UNVERIFIED**
- Checkpoint loading: **NOT PERFORMED**
- Processor execution: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Oracle-free runtime data flow: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Artifact Integrity

- Audit script SHA-256: `{digest(ROOT / EXPERIMENT)}`
- Evidence SHA-256: `{digest(ROOT / EVIDENCE)}`
- Checkpoint header SHA-256: `{header['header_sha256']}`
- Configuration SHA-256: `{report['configuration_sha256']}`
- Installed policy source SHA-256: `{report['policy_source_sha256']}`

## Next Research Activity

Day 35 Block 2 will investigate the actual
processor, tokenizer, configuration and
recorded LIBERO input-schema requirements.

The next stages should verify model compatibility
without prematurely attempting full CUDA inference
or authorizing reasoning-adapter conditioning.
"""

note_path = ROOT / NOTE

require(
    not note_path.exists() and not note_path.is_symlink(),
    "Refusing to overwrite research note",
)

note_path.parent.mkdir(parents=True, exist_ok=True)

with note_path.open("x", encoding="utf-8") as stream:
    stream.write(note.rstrip("\n") + "\n")

print("PASS: detailed Block 1 research note saved")


section("9. VERIFY EXACTLY FOUR RESEARCH ARTIFACTS")

expected_final = {
    "?? " + relative
    for relative in ARTIFACTS
}

require(
    status() == expected_final,
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)

for relative in sorted(ARTIFACTS):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Missing or invalid research artifact: " + relative,
    )

    print("PASS:", relative)

print("PASS: exactly four Block 1 artifacts")
print("PASS: no unrelated repository modifications")


section("10. STAGE AND VALIDATE")

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git(
        "diff",
        "--cached",
        "--name-only",
    ).splitlines()
)

require(
    staged == ARTIFACTS,
    "Unexpected staged files",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: four research artifacts staged")
print("PASS: Git whitespace validation")


section("11. COMMIT DAY 35 BLOCK 1")

run_git(
    "commit",
    "-m",
    "Day 35 Block 1: audit SmolVLA checkpoint architecture metadata",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 1 committed")
print("Commit:", commit)


section("12. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization failed",
)

require(
    not status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 35 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)
print("Checkpoint tensor entries: 788")
print("Declared tensor elements: 604,934,176")
print("Checkpoint tensor metadata: VERIFIED IN TESTED SCOPE")
print("Recorded LIBERO feature shapes: MATCH CONFIG DECLARATIONS")
print("Checkpoint architecture compatibility: UNVERIFIED")
print("Checkpoint payload loaded: NO")
print("Processor execution: NOT PERFORMED")
print("Full SmolVLA inference: NOT EXECUTED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 35 BLOCK 1 RESEARCH CLOSURE COMPLETE")
