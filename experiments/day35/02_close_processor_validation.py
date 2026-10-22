"""Day 35 Block 2 — close offline processor validation.

Review three completed diagnostics, preserve their limitations,
write a research note and push the approved artifacts.

No model construction, checkpoint loading, inference,
reasoning conditioning, optimizer or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "5a84bcf"

SCRIPTS = [
    "experiments/day35/02_test_processor_inputs.py",
    "experiments/day35/02b_audit_tokenizer_assets.py",
    "experiments/day35/02c_verify_local_tokenizer_processor.py",
    "experiments/day35/02_close_processor_validation.py",
]
OUTPUTS = [
    "outputs/day35/02_processor_input_diagnostics.json",
    "outputs/day35/02b_tokenizer_assets.json",
    "outputs/day35/02c_local_tokenizer_processor.json",
]
NOTE = "notes/day35_block2_processor_validation.md"
ARTIFACTS = set(SCRIPTS + OUTPUTS + [NOTE])


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def run_git(*args):
    subprocess.run(
        ["git", *args], cwd=ROOT, check=True
    )


def status():
    return set(
        subprocess.check_output(
            ["git", "status", "--porcelain",
             "--untracked-files=all"],
            cwd=ROOT, text=True
        ).splitlines()
    )


def read_json(relative):
    path = ROOT / relative
    require(path.is_file() and not path.is_symlink(),
            "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def hash_file(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def section(name):
    print("\n" + "=" * 66)
    print(name)
    print("=" * 66)


section("DAY 35 BLOCK 2 — PROCESSOR RESEARCH CLOSURE")

require(git("rev-parse", "--short", "HEAD") == BASELINE,
        "Unexpected Git baseline")
require(git("branch", "--show-current") == "main",
        "Expected main branch")
require(git("rev-parse", "HEAD") ==
        git("rev-parse", "origin/main"),
        "Repository not synchronized")
require(not git("diff", "--cached", "--name-only"),
        "Unexpected staged changes")

expected_initial = {
    "?? " + path for path in SCRIPTS + OUTPUTS
}

require(status() == expected_initial,
        "Unexpected working-tree changes: " + repr(sorted(status())))
require(not (ROOT / NOTE).exists(),
        "Refusing to overwrite research note")

for relative in SCRIPTS:
    path = ROOT / relative
    require(path.is_file() and not path.is_symlink(),
            "Missing script: " + relative)
    ast.parse(path.read_text(encoding="utf-8"))

print("PASS: Block 1 closing commit verified")
print("PASS: branch synchronized")
print("PASS: four research scripts parse")
print("PASS: only expected Block 2 artifacts are untracked")


section("1. REVIEW PREVIOUS RESEARCH EVIDENCE")

block1 = read_json(
    "outputs/day35/01_checkpoint_architecture_audit.json"
)
original = read_json(OUTPUTS[0])
discovery = read_json(OUTPUTS[1])
local = read_json(OUTPUTS[2])

require(
    block1["status"] ==
    "CHECKPOINT_ARCHITECTURE_METADATA_AUDIT_PASSED",
    "Block 1 not closed"
)
require(
    original["status"] == "PROCESSOR_DIAGNOSTIC_COMPLETED",
    "Initial diagnostic not completed"
)
require(
    discovery["status"] ==
    "OFFLINE_TOKENIZER_ASSET_AUDIT_COMPLETED",
    "Tokenizer discovery incomplete"
)
require(
    local["status"] ==
    "LOCAL_TOKENIZER_PROCESSOR_DIAGNOSTIC_COMPLETED",
    "Local processor diagnostic incomplete"
)

for record in (block1, original, discovery, local):
    require(record["optimizer_steps"] == 0,
            "Optimizer steps unexpectedly recorded")
    require(record["adapter_conditioning_authorized"] is False,
            "Adapter conditioning unexpectedly authorized")
    require(record["training_readiness"] is False,
            "Training prematurely authorized")
    for gate in ("G5", "G6", "G7"):
        require(record["gates"][gate] == "UNVERIFIED",
                "Research gate unexpectedly promoted")

print("PASS: Block 1 architecture evidence preserved")
print("PASS: all three Block 2 diagnostic records reviewed")
print("PASS: research gate restrictions preserved")


section("2. VERIFY THE ORIGINAL OFFLINE BLOCKER")

original_results = original["results"]

require(
    original_results["config"]["status"] == "PASS",
    "Original config did not load"
)
require(
    original_results["tokenizer"]["status"] == "FAILED",
    "Original tokenizer failure not recorded"
)
require(
    original_results["processor_factory"]["status"] == "FAILED",
    "Original processor factory failure not recorded"
)
require(
    original_results["libero_observation"]["status"] == "PASS",
    "Original LIBERO observation not verified"
)
require(
    original_results["processor_execution"]["status"] == "NOT_TESTED",
    "Unexpected original processor execution"
)

print("PASS: original remote-model-ID tokenizer failure recorded")
print("PASS: original processor-construction failure recorded")


section("3. VERIFY LOCAL ASSET DISCOVERY")

asset_dir = Path(local["local_tokenizer_directory"])

require(asset_dir.is_dir() and not asset_dir.is_symlink(),
        "Local tokenizer directory unavailable")

expected_assets = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
}

for name in sorted(expected_assets):
    path = asset_dir / name
    require(path.is_file() and not path.is_symlink(),
            "Local tokenizer file missing: " + name)
    print("PASS: local asset:", name)

require(
    discovery["expected_model_id"] ==
    "HuggingFaceTB/SmolVLM2-500M-Instruct",
    "Unexpected required tokenizer model ID"
)
require(discovery["scan_truncated"] is False,
        "Local asset discovery was truncated")

print("PASS: bounded tokenizer asset discovery recorded")


section("4. VERIFY LOCAL TOKENIZER EXECUTION")

result = local["results"]
checks = (
    "tokenizer_metadata",
    "tokenizer_load",
    "processor_factory",
    "libero_input",
    "processor_execution",
)

for check in checks:
    require(result[check]["status"] == "PASS",
            "Diagnostic did not pass: " + check)
    print("PASS:", check)

tokenizer = result["tokenizer_load"]
metadata = result["tokenizer_metadata"]

require(tokenizer["tokenizer_class"] == "GPT2Tokenizer",
        "Unexpected tokenizer class")
require(tokenizer["vocabulary_size"] == 49280,
        "Unexpected vocabulary size")
require(0 < tokenizer["token_count"] <= 48,
        "Invalid token sequence length")
require(tokenizer["has_attention_mask"] is True,
        "Attention mask absent")
require(tokenizer["local_assets_used"] is True,
        "Offline local assets not recorded")
require(
    tokenizer["correct_original_tokenizer_provenance_verified"]
    is False,
    "Unsupported tokenizer identity claim"
)
require(metadata["identity_verified"] is False,
        "Unsupported tokenizer identity claim")

require(
    hash_file(asset_dir / "tokenizer.json") ==
    metadata["tokenizer_json_sha256"],
    "Local tokenizer file fingerprint changed"
)

print("PASS: local GPT2Tokenizer loaded")
print("PASS: task encoded in", tokenizer["token_count"], "tokens")
print("PASS: tokenizer provenance remains UNVERIFIED")


section("5. VERIFY PROCESSOR OUTPUT")

factory = result["processor_factory"]

require(factory["temporary_tokenizer_path_used"] is True,
        "Local tokenizer substitution not recorded")
require(factory["dataset_stats_supplied"] is False,
        "Unexpected dataset statistics claim")
require(
    factory["original_vlm_model_name"] ==
    "HuggingFaceTB/SmolVLM2-500M-Instruct",
    "Original model identity changed"
)

processed = result["processor_execution"]

expected_shapes = {
    "observation.images.image": [1, 3, 256, 256],
    "observation.images.image2": [1, 3, 256, 256],
    "observation.state": [1, 8],
    "observation.language.tokens": [1, 20],
    "observation.language.attention_mask": [1, 20],
}

require(processed["tensor_shapes"] == expected_shapes,
        "Processed tensor shapes differ")

require(
    processed["tensor_dtypes"][
        "observation.language.tokens"
    ] == "torch.int64",
    "Unexpected language-token dtype"
)
require(
    processed["tensor_dtypes"][
        "observation.language.attention_mask"
    ] == "torch.bool",
    "Unexpected attention-mask dtype"
)
require(processed["all_output_tensors_on_cpu"] is True,
        "Processor did not remain on CPU")
require(
    processed["complete_smolvla_input_schema_verified"] is False,
    "Complete input schema prematurely verified"
)
require(processed["task_authenticity_verified"] is False,
        "Runtime task authenticity prematurely verified")

extra_keys = sorted(
    set(processed["output_keys"]) -
    set(expected_shapes) - {"task"}
)

expected_extras = {
    "action", "info", "next.done",
    "next.reward", "next.truncated",
}
require(
    set(extra_keys) == expected_extras,
    "Unexpected additional processor outputs"
)

print("PASS: five expected prepared tensors")
print("PASS: all prepared tensors remained on CPU")
print("IMPORTANT: additional processor outputs require inspection")
print("Additional keys:", extra_keys)
print("NOTE: their origins and inference influence remain unverified")


section("6. VERIFY OBSERVATION AND EXPERIMENT LIMITATIONS")

libero = result["libero_input"]

require(libero["tensor_continuity_verified"] is True,
        "LIBERO observation continuity missing")
require(libero["live_task_authenticity_verified"] is False,
        "Task authenticity prematurely verified")
require(libero["gold_reasoning_included"] is False,
        "Gold reasoning included")
require(libero["expert_future_actions_included"] is False,
        "Future expert actions included")

require(local["processor_execution_verified"] is True,
        "Processor success not recorded")
require(local["original_tokenizer_provenance_verified"] is False,
        "Tokenizer identity prematurely verified")
require(local["complete_policy_input_schema_verified"] is False,
        "Complete input schema prematurely verified")

for field in (
    "model_checkpoint_loaded",
    "policy_inference_executed",
    "policy_actions_generated",
    "non_oracle_reasoning_generator_verified",
    "live_causal_input_verified",
    "runtime_instruction_authenticated",
    "global_adapter_enforcement_verified",
    "adapter_conditioning_authorized",
    "training_readiness",
    "training_performed",
):
    require(local[field] is False,
            "Unsupported scientific claim: " + field)

print("PASS: recorded LIBERO data continuity maintained")
print("PASS: no model checkpoint loaded")
print("PASS: no policy inference or action generation")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: optimizer steps ZERO")


section("7. CREATE BLOCK 2 RESEARCH NOTE")

recorded_at = datetime.now().astimezone().isoformat()

note = f"""# Day 35 Block 2 — Offline SmolVLA Processor Validation

**Closure recorded:** {recorded_at}

**Starting commit:** `{BASELINE}`

## Objective

Validate local tokenizer availability, CPU processor
construction and actual preprocessing of a recorded
LIBERO-Spatial observation without executing SmolVLA.

## Initial Failure

The processor initially attempted to use the model
identifier `HuggingFaceTB/SmolVLM2-500M-Instruct`.

The required tokenizer was not present in the accessible
Hugging Face cache, so both tokenizer loading and
processor construction failed in offline mode.

## Local Asset Discovery

A bounded local asset search identified:

`{asset_dir}`

This directory contains tokenizer JSON, vocabulary,
merges and special-token metadata.

## Executed Diagnostics

All five local diagnostic checks passed:

1. Tokenizer metadata parsed.
2. The local tokenizer loaded and encoded task text.
3. The SmolVLA processor factory constructed CPU pipelines.
4. The recorded LIBERO observation passed continuity checks.
5. The processor produced a dictionary of prepared inputs.

Tokenizer class: **{tokenizer['tokenizer_class']}**

Vocabulary size: **{tokenizer['vocabulary_size']:,}**

Task token count: **{tokenizer['token_count']}**

## Prepared Tensor Shapes

| Tensor | Shape |
|---|---|
| First camera | `[1, 3, 256, 256]` |
| Second camera | `[1, 3, 256, 256]` |
| Robot state | `[1, 8]` |
| Language tokens | `[1, 20]` |
| Language attention mask | `[1, 20]` |

All reported output tensors remained on CPU.

## Unexpected/Additional Output Keys

The processor output also contained:

- `action`
- `info`
- `next.done`
- `next.reward`
- `next.truncated`

These keys were not supplied as actual expert future
actions or observed rewards in the diagnostic input.

**Their origin, values and possible influence on policy
inference were not established.**

A future experiment must inspect their creation and
confirm that training-only or placeholder fields cannot
introduce oracle information during action selection.

## Interpretation and Limitations

The local processor execution pathway has been demonstrated.

However, the local tokenizer's identity as the original
canonical tokenizer required by the checkpoint remains
**UNVERIFIED**.

The model configuration was changed in memory to use the
local tokenizer directory. The on-disk checkpoint config
was not intentionally modified.

No dataset normalization statistics were supplied to
the processor factory.

Complete SmolVLA inference input compatibility remains
**UNVERIFIED**.

The task instruction was a recorded diagnostic string,
not an independently authenticated live task command.

No SmolVLA model was instantiated.

No model weights were loaded.

No policy forward pass or robotic action generation occurred.

## Scientific Gate Decision

- Offline local tokenization: **VERIFIED IN TESTED SCOPE**
- CPU processor construction: **VERIFIED**
- CPU preprocessing execution: **VERIFIED**
- Recorded LIBERO tensor continuity: **VERIFIED**
- Canonical tokenizer identity: **UNVERIFIED**
- Extra processor-field provenance: **UNVERIFIED**
- Full policy input schema: **UNVERIFIED**
- Checkpoint load compatibility: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal input availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Research Artifacts

- `{OUTPUTS[0]}`
- `{OUTPUTS[1]}`
- `{OUTPUTS[2]}`

Local tokenizer SHA-256:
`{metadata['tokenizer_json_sha256']}`

## Next Research Direction

Block 3 should first inspect the origins of the additional
processor keys and the installed policy's use of prepared
inputs, then evaluate host/GPU memory feasibility and model
load compatibility.

Do not authorize conditioning or training because
preprocessing passed.
"""

note_path = ROOT / NOTE
note_path.parent.mkdir(parents=True, exist_ok=True)

with note_path.open("x", encoding="utf-8") as stream:
    stream.write(note.rstrip("\n") + "\n")

print("PASS: detailed Block 2 research note saved")


section("8. VALIDATE AND COMMIT RESEARCH ARTIFACTS")

require(
    status() == {"?? " + path for path in ARTIFACTS},
    "Unexpected repository changes before commit"
)

for relative in sorted(ARTIFACTS):
    path = ROOT / relative
    require(
        path.is_file() and path.stat().st_size > 0,
        "Missing research artifact: " + relative
    )
    print("PASS:", relative)

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)
require(staged == ARTIFACTS,
        "Unexpected staged artifact set")

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

run_git(
    "commit", "-m",
    "Day 35 Block 2: validate local SmolVLA CPU processor"
)

commit = git("rev-parse", "--short", "HEAD")
print("PASS: Block 2 committed:", commit)


section("9. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Push synchronization failed"
)
require(not status(), "Working tree not clean")

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 35 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Final Block 2 commit:", commit)

print("Local tokenizer: LOADED")
print("CPU processor construction: PASSED")
print("CPU processor execution: PASSED")
print("Additional processor-key provenance: UNVERIFIED")
print("Canonical tokenizer identity: UNVERIFIED")
print("Full policy input schema: UNVERIFIED")
print("Full SmolVLA inference: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 35 BLOCK 2 RESEARCH CLOSURE COMPLETE")
