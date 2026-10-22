"""Day 36 Block 2 — research evidence and Git closure.

Verify meta-model parameter descriptors independently against
the checkpoint header, document the exact compatibility scope,
then commit and push four research artifacts.

No checkpoint tensor payloads are loaded. No model forward,
action generation, optimizer, adapter conditioning or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "a063cc7"

EXPERIMENT = (
    "experiments/day36/"
    "02_test_meta_checkpoint_compatibility.py"
)
CLOSURE = (
    "experiments/day36/"
    "02_close_meta_checkpoint_compatibility.py"
)
EVIDENCE = (
    "outputs/day36/"
    "02_meta_checkpoint_compatibility.json"
)
NOTE = "notes/day36_block2_meta_checkpoint_compatibility.md"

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
    output = subprocess.check_output(
        [
            "git", "status", "--porcelain",
            "--untracked-files=all",
        ],
        cwd=ROOT,
        text=True,
    )
    return set(output.splitlines())


def load(relative):
    path = ROOT / relative
    require(
        path.is_file() and not path.is_symlink(),
        "Missing evidence: " + relative,
    )
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def section(label):
    print("\n" + "=" * 68)
    print(label)
    print("=" * 68)


section("DAY 36 BLOCK 2 — META MODEL RESEARCH CLOSURE")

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
    git("config", "user.email") == "yahyarimi01@gmail.com",
    "Unexpected Git author",
)
require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged files",
)

require(
    status() == {
        "?? " + EXPERIMENT,
        "?? " + EVIDENCE,
        "?? " + CLOSURE,
    },
    "Unexpected working-tree changes: "
    + repr(sorted(status())),
)

require(
    not (ROOT / NOTE).exists(),
    "Refusing to overwrite the research note",
)

for relative in (EXPERIMENT, CLOSURE):
    ast.parse(
        (ROOT / relative).read_text(encoding="utf-8")
    )

print("PASS: Block 1 Git baseline verified")
print("PASS: repository synchronized")
print("PASS: Git author verified")
print("PASS: both Python scripts parse")
print("PASS: no unrelated modifications")


section("1. VERIFY PREVIOUS RESEARCH BASELINE")

block1 = load(
    "outputs/day36/01_inference_input_boundary.json"
)
day35 = load(
    "outputs/day35/04_final_gate_review.json"
)

require(
    block1["status"] ==
    "LOCAL_INFERENCE_BOUNDARY_TEST_PASSED",
    "Day 36 Block 1 incomplete",
)
require(
    block1["negative_tests_passed"] == 10,
    "Earlier negative-test evidence incomplete",
)
require(
    day35["status"] ==
    "DAY35_EVIDENCE_REVIEW_PASSED",
    "Day 35 baseline incomplete",
)

for record in (block1, day35):
    require(
        record["optimizer_steps"] == 0,
        "Unexpected previous optimizer steps",
    )
    require(
        record["adapter_conditioning_authorized"] is False,
        "Adapter conditioning prematurely authorized",
    )
    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate unexpectedly promoted",
        )

print("PASS: Day 35 final evidence verified")
print("PASS: Day 36 Block 1 evidence verified")
print("PASS: prior scientific restrictions preserved")


section("2. VERIFY ORIGINAL BLOCK 2 EXPERIMENT")

record = load(EVIDENCE)

require(
    record["research_day"] == 36
    and record["block"] == 2,
    "Incorrect experiment identity",
)
require(
    record["baseline_commit"] == BASELINE,
    "Incorrect experiment baseline",
)
require(
    record["status"] ==
    "META_ARCHITECTURE_DIAGNOSTIC_COMPLETED",
    "Meta architecture audit incomplete",
)

when = datetime.fromisoformat(
    record["execution_recorded_at"]
)
require(
    when.tzinfo is not None,
    "Experiment timestamp missing timezone",
)

meta = record["meta_construction"]
comparison = record["compatibility_comparison"]

require(
    meta["status"] ==
    "META_MODEL_CONSTRUCTION_PASSED",
    "Meta construction did not succeed",
)
require(
    meta["config_loaded"] is True,
    "Policy configuration not loaded",
)
require(
    meta["model_construction_succeeded"] is True,
    "Model architecture not constructed",
)
require(
    meta["state_dict_available"] is True,
    "Model state_dict unavailable",
)
require(
    meta["pretrained_vlm_weight_loading_disabled"] is True,
    "Pretrained VLM weight loading not disabled",
)
require(
    meta["checkpoint_payload_loaded"] is False,
    "Checkpoint payload unexpectedly loaded",
)
require(
    meta["policy_forward_executed"] is False,
    "Unexpected model forward execution",
)

require(
    meta["state_dict_entries"] == 788,
    "Unexpected model state_dict size",
)
require(
    record["checkpoint_tensor_count"] == 788,
    "Unexpected checkpoint tensor count",
)

print("PASS: actual meta-device policy construction")
print("PASS: policy state_dict obtained")
print("PASS: 788 model state_dict entries")
print("PASS: pretrained VLM loading disabled")
print("PASS: no checkpoint payload loading")


section("3. RECHECK CHECKPOINT HEADER AND STATE_DICT")

checkpoint = Path(record["checkpoint_path"])
source = Path(record["installed_policy_source"])

require(
    checkpoint.is_file() and not checkpoint.is_symlink(),
    "Checkpoint file missing",
)
require(
    source.is_file() and not source.is_symlink(),
    "Installed policy source missing",
)

require(
    digest(source) ==
    record["installed_policy_source_sha256"],
    "Installed policy source changed",
)

with checkpoint.open("rb") as stream:
    length_bytes = stream.read(8)

    require(
        len(length_bytes) == 8,
        "Incomplete Safetensors header prefix",
    )

    header_length = struct.unpack("<Q", length_bytes)[0]

    require(
        2 <= header_length <= 32 * 1024 * 1024,
        "Invalid Safetensors header length",
    )

    raw_header = stream.read(header_length)

require(
    len(raw_header) == header_length,
    "Incomplete Safetensors header",
)
require(
    sha256(raw_header).hexdigest() ==
    record["checkpoint_header_sha256"],
    "Checkpoint header fingerprint changed",
)

header = json.loads(raw_header.decode("utf-8"))
checkpoint_entries = {
    key: entry
    for key, entry in header.items()
    if key != "__metadata__"
}

model_entries = meta["state_dict_descriptors"]

require(
    len(checkpoint_entries) == 788
    and len(model_entries) == 788,
    "Incorrect tensor inventory sizes",
)

checkpoint_keys = set(checkpoint_entries)
model_keys = set(model_entries)

missing = sorted(model_keys - checkpoint_keys)
unexpected = sorted(checkpoint_keys - model_keys)

shape_mismatches = []

for name in sorted(model_keys & checkpoint_keys):
    if (
        model_entries[name]["shape"] !=
        checkpoint_entries[name]["shape"]
    ):
        shape_mismatches.append(name)

require(
    not missing,
    "Model keys missing from checkpoint: "
    + repr(missing[:10]),
)
require(
    not unexpected,
    "Unexpected checkpoint keys: "
    + repr(unexpected[:10]),
)
require(
    not shape_mismatches,
    "Parameter shape mismatches: "
    + repr(shape_mismatches[:10]),
)

require(
    comparison["comparison_executed"] is True,
    "Original parameter comparison not executed",
)
require(
    comparison["all_keys_and_shapes_match"] is True,
    "Original parameter comparison did not pass",
)
require(
    comparison["missing_checkpoint_keys"] == []
    and comparison["unexpected_checkpoint_keys"] == []
    and comparison["shape_mismatches"] == [],
    "Original mismatch inventory inconsistent",
)

devices = {}
for entry in model_entries.values():
    name = entry["device"]
    devices[name] = devices.get(name, 0) + 1

require(
    devices == meta["parameter_devices"],
    "Recorded model device inventory inconsistent",
)

print("PASS: checkpoint header SHA-256 preserved")
print("PASS: installed policy source SHA-256 preserved")
print("PASS: exactly 788 matching parameter names")
print("PASS: zero missing keys")
print("PASS: zero unexpected keys")
print("PASS: zero tensor shape mismatches")
print("Model state_dict device distribution:", devices)

print(
    "NOTE: model key/shape compatibility does not "
    "prove checkpoint payload integrity or loading."
)


section("4. VERIFY CONFIGURATION AND TEST CONDITIONS")

config = json.loads(
    (
        checkpoint.parent / "config.json"
    ).read_text(encoding="utf-8")
)

require(
    config["type"] == "smolvla",
    "Unexpected policy configuration",
)
require(
    config["vlm_model_name"] ==
    record["original_vlm_identifier"],
    "Original VLM model identifier changed",
)

require(
    record["local_backbone_config_present"] is True,
    "Local backbone configuration not found",
)
require(
    meta["vlm_config_source"] == "local_backbone_assets",
    "Unexpected backbone config source",
)

print("PASS: original checkpoint config preserved")
print("PASS: local backbone configuration used")
print("PASS: pretrained backbone weight loading disabled")

print(
    "NOTE: this matches the architecture under "
    "the tested local backbone configuration."
)


section("5. VERIFY SCIENTIFIC RESTRICTIONS")

require(
    record["architecture_key_shape_compatibility_verified"]
    is True,
    "Architecture key/shape match not recorded",
)

for field in (
    "full_checkpoint_load_compatibility_verified",
    "checkpoint_tensor_payload_loaded",
    "full_policy_inference_executed",
    "policy_actions_generated",
    "canonical_tokenizer_identity_verified",
    "complete_policy_input_schema_verified",
    "global_policy_input_enforcement_verified",
    "non_oracle_reasoning_generator_verified",
    "live_causal_availability_verified",
    "runtime_instruction_authenticated",
    "oracle_free_runtime_dataflow_verified",
    "global_adapter_enforcement_verified",
    "adapter_conditioning_authorized",
    "optimizer_created",
    "training_performed",
    "training_readiness",
):
    require(
        record[field] is False,
        "Unsupported scientific claim: " + field,
    )

require(
    record["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        record["gates"][gate] == "UNVERIFIED",
        "Gate unexpectedly promoted",
    )

print("PASS: full checkpoint load UNVERIFIED")
print("PASS: full policy inference NOT EXECUTED")
print("PASS: canonical tokenizer identity UNVERIFIED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("6. CREATE RESEARCH NOTE")

note = f"""# Day 36 Block 2 — SmolVLA Meta-Architecture Compatibility

**Experiment recorded:** {record['execution_recorded_at']}

**Starting commit:** `{BASELINE}`

## Objective

Construct the installed SmolVLA policy architecture
on PyTorch's meta device and independently compare
its parameter names and tensor shapes against the
788 entries in the local LIBERO checkpoint.

This investigation does not load checkpoint tensor
payloads or execute policy inference.

## Model Construction

- Installed implementation: `SmolVLAPolicy`
- Model construction: **PASSED**
- Model state_dict creation: **PASSED**
- Original VLM identifier:
  `{record['original_vlm_identifier']}`
- Architecture configuration: local backbone assets
- Pretrained VLM weight loading: disabled
- Observed model state_dict device counts: `{devices}`

The experiment used a meta-device context to avoid
allocating the checkpoint's actual tensor payloads.

## Checkpoint Architecture Comparison

| Measurement | Result |
|---|---|
| Model state_dict entries | 788 |
| Checkpoint tensor entries | 788 |
| Missing model keys | 0 |
| Unexpected checkpoint keys | 0 |
| Parameter shape mismatches | 0 |
| Complete key/shape agreement | PASS |

All 788 parameter names and shapes matched.

Checkpoint header SHA-256:
`{record['checkpoint_header_sha256']}`

Installed model source SHA-256:
`{record['installed_policy_source_sha256']}`

## Scientific Interpretation

The meta-constructed SmolVLA architecture matches
the local checkpoint's tensor keys and shapes exactly.

This is stronger evidence than static source inspection
or checking checkpoint tensor naming patterns alone.

However, the result applies to the tested configuration
with local backbone configuration assets and pretrained
VLM weight loading disabled.

**It does not prove that the checkpoint payloads load
correctly or that the instantiated model will produce
valid actions.**

Checkpoint/model dtype differences, actual checkpoint
deserialization, CPU/GPU memory consumption, and
inference-time activations require further testing.

## Remaining Restrictions

- Architecture key/shape matching: VERIFIED
- Full checkpoint weight loading: UNVERIFIED
- Model inference: NOT EXECUTED
- Robot action generation: NOT PERFORMED
- Canonical tokenizer identity: UNVERIFIED
- Complete policy input schema: UNVERIFIED
- Global inference boundary enforcement: UNVERIFIED
- Non-oracle reasoning generator: UNVERIFIED
- Live causal availability: UNVERIFIED
- Runtime instruction authenticity: UNVERIFIED
- Oracle-free runtime dataflow: UNVERIFIED
- Global adapter enforcement: UNVERIFIED
- Adapter conditioning: DENIED
- G5/G6/G7: UNVERIFIED
- Training readiness: FALSE
- Optimizer steps: ZERO
- Learned training: NOT PERFORMED

## Next Research Activity

Block 3 should assess safe checkpoint loading and
unconditioned SmolVLA action-generation feasibility.

Before policy inference:

1. Confirm available RAM and GPU memory.
2. Establish a memory-limited checkpoint load strategy.
3. Preserve the five-tensor inference-input boundary.
4. Inspect policy-specific action-selection requirements.
5. Keep oracle reasoning, expert future actions, reward
   labels, and adapter conditioning outside inference.

The next result must distinguish successful weight loading
from successful action generation.
"""

note_path = ROOT / NOTE
note_path.parent.mkdir(parents=True, exist_ok=True)

with note_path.open("x", encoding="utf-8") as stream:
    stream.write(note.rstrip("\n") + "\n")

print("PASS: Block 2 research note saved")


section("7. VERIFY EXACT ARTIFACT SCOPE")

require(
    status() == {
        "?? " + name
        for name in ARTIFACTS
    },
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)

for relative in sorted(ARTIFACTS):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Missing or invalid artifact: " + relative,
    )

    print("PASS:", relative)

print("PASS: exactly four Block 2 research artifacts")
print("PASS: no unrelated repository modifications")


section("8. STAGE AND COMMIT")

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(
    staged == ARTIFACTS,
    "Unexpected staged files",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly four artifacts staged")
print("PASS: Git whitespace validation")

run_git(
    "commit",
    "-m",
    "Day 36 Block 2: verify SmolVLA checkpoint architecture match",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 2 committed")
print("Commit:", commit)


section("9. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository synchronization failed",
)
require(
    not status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 36 BLOCK 2 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)

print("Meta architecture construction: PASSED")
print("Model state_dict entries: 788")
print("Checkpoint tensor entries: 788")
print("Missing keys: ZERO")
print("Unexpected keys: ZERO")
print("Shape mismatches: ZERO")
print("Model/checkpoint key-shape compatibility: VERIFIED")

print("Checkpoint payload loaded: NO")
print("Full checkpoint load compatibility: UNVERIFIED")
print("Full SmolVLA inference: NOT EXECUTED")
print("Policy action generation: NOT PERFORMED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 36 BLOCK 2 RESEARCH CLOSURE COMPLETE")
