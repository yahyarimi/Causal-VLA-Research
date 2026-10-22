"""Day 36 Block 1: verify, document, commit and push evidence.

This closes a locally tested inference-input allowlist experiment.
It does not claim global runtime enforcement or real policy inference.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "71ca382"

EXPERIMENT = "experiments/day36/01_test_inference_input_boundary.py"
CLOSURE = "experiments/day36/01_close_inference_input_boundary.py"
EVIDENCE = "outputs/day36/01_inference_input_boundary.json"
NOTE = "notes/day36_block1_inference_input_boundary.md"

ARTIFACTS = {EXPERIMENT, CLOSURE, EVIDENCE, NOTE}

EXPECTED_SHAPES = {
    "observation.images.image": [1, 3, 256, 256],
    "observation.images.image2": [1, 3, 256, 256],
    "observation.state": [1, 8],
    "observation.language.tokens": [1, 20],
    "observation.language.attention_mask": [1, 20],
}

EXPECTED_DTYPES = {
    "observation.images.image": "torch.float32",
    "observation.images.image2": "torch.float32",
    "observation.state": "torch.float32",
    "observation.language.tokens": "torch.int64",
    "observation.language.attention_mask": "torch.bool",
}

EXPECTED_TESTS = {
    "gold_reasoning_injection",
    "future_expert_actions_injection",
    "populated_action_injection",
    "populated_reward_injection",
    "populated_done_injection",
    "missing_robot_state",
    "invalid_state_shape",
    "invalid_token_dtype",
    "nonfinite_camera_pixel",
    "invalid_attention_mask_shape",
}

EXTRA_FIELDS = {
    "action",
    "info",
    "next.done",
    "next.reward",
    "next.truncated",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def run_git(*args):
    subprocess.run(["git", *args], cwd=ROOT, check=True)


def status():
    return set(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT, text=True,
        ).splitlines()
    )


def read_json(relative):
    path = ROOT / relative
    require(
        path.is_file() and not path.is_symlink(),
        "Missing research evidence: " + relative,
    )
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 36 BLOCK 1 — RESEARCH EVIDENCE CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 35 closing commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Repository not synchronized",
)
require(
    git("config", "user.email") == "yahyarimi01@gmail.com",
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
    "Unexpected working-tree changes: " + repr(sorted(status())),
)
require(
    not (ROOT / NOTE).exists(),
    "Refusing to overwrite existing research note",
)

for relative in (EXPERIMENT, CLOSURE):
    ast.parse((ROOT / relative).read_text(encoding="utf-8"))

print("PASS: Day 35 final commit verified")
print("PASS: repository synchronized")
print("PASS: Git author verified")
print("PASS: both scripts parse")
print("PASS: no unrelated repository changes")


section("1. VERIFY PREVIOUS SCIENTIFIC BASELINE")

day35 = read_json("outputs/day35/04_final_gate_review.json")

require(
    day35["status"] == "DAY35_EVIDENCE_REVIEW_PASSED",
    "Day 35 review incomplete",
)
require(
    day35["completed_blocks"] == [1, 2, 3, 4],
    "Day 35 was not fully closed",
)
require(
    day35["cpu_processor_execution_verified"] is True,
    "Previous CPU processor execution missing",
)
require(
    day35["checkpoint_loaded"] is False,
    "Unexpected earlier checkpoint loading",
)
require(
    day35["optimizer_steps"] == 0,
    "Unexpected earlier optimizer steps",
)
require(
    day35["adapter_conditioning_authorized"] is False,
    "Previous adapter conditioning unexpectedly authorized",
)

for gate in ("G5", "G6", "G7"):
    require(
        day35["gates"][gate] == "UNVERIFIED",
        "Previous research gate changed",
    )

print("PASS: Day 35 experimental baseline")
print("PASS: previous scientific restrictions preserved")


section("2. VERIFY ORIGINAL DAY 36 EXPERIMENT")

record = read_json(EVIDENCE)

require(
    record["research_day"] == 36 and record["block"] == 1,
    "Incorrect research experiment identity",
)
require(
    record["baseline_commit"] == BASELINE,
    "Incorrect experimental baseline",
)
require(
    record["status"] == "LOCAL_INFERENCE_BOUNDARY_TEST_PASSED",
    "Boundary experiment did not pass",
)

timestamp = datetime.fromisoformat(
    record["execution_recorded_at"]
)
require(timestamp.tzinfo is not None, "Timestamp lacks timezone")

test = record["cpu_test"]

require(
    test["status"] == "INFERENCE_ALLOWLIST_CPU_TEST_PASSED",
    "Isolated CPU experiment incomplete",
)
require(
    test["source_tensor_continuity_verified"] is True,
    "Real observation continuity missing",
)
require(
    test["preprocessor_executed"] is True,
    "Actual processor execution not verified",
)
require(
    test["source_task_nonempty_verified"] is True,
    "Original instruction validation missing",
)

print("PASS: real LIBERO observation continuity")
print("PASS: original task validated before preprocessing")
print("PASS: actual CPU preprocessing executed")
print("PASS: experiment timestamp preserved")


section("3. VERIFY TASK REPRESENTATION CORRECTION")

require(
    test["processed_task_metadata_type"] == "list",
    "Unexpected processed task metadata representation",
)
require(
    test["processed_task_metadata_is_none"] is False,
    "Unexpected processed task None value",
)
require(
    test["processed_task_metadata_excluded"] is True,
    "Raw task metadata was not excluded",
)

preview = test["processed_task_metadata_preview"]

require(
    isinstance(preview, str)
    and "pick up the black bowl" in preview,
    "Expected diagnostic task metadata missing",
)

print("PASS: original task text checked before processing")
print("PASS: processor output task representation is a list")
print("PASS: task metadata excluded from inference payload")

print(
    "NOTE: task-text authenticity remains "
    "independently UNVERIFIED"
)


section("4. VERIFY EXACT FIVE-TENSOR ALLOWLIST")

require(
    set(test["allowlisted_inference_keys"]) ==
    set(EXPECTED_SHAPES),
    "Unexpected inference payload keys",
)
require(
    test["allowlisted_tensor_shapes"] == EXPECTED_SHAPES,
    "Unexpected inference tensor shapes",
)
require(
    test["allowlisted_tensor_dtypes"] == EXPECTED_DTYPES,
    "Unexpected inference tensor dtypes",
)
require(
    test["default_and_task_fields_excluded"] is True,
    "Default fields were not excluded",
)
require(
    test["allowed_tensor_values_preserved"] is True,
    "Inference tensor values were altered",
)

original_keys = set(test["original_processor_output_keys"])

require(
    EXTRA_FIELDS.issubset(original_keys),
    "Expected default fields absent from original output",
)
require(
    set(EXPECTED_SHAPES).issubset(original_keys),
    "Expected tensor fields missing from processor output",
)

for name, shape in EXPECTED_SHAPES.items():
    print("PASS:", name, shape, EXPECTED_DTYPES[name])

print("PASS: exactly five permitted inference tensors")
print("PASS: task and default fields excluded")
print("PASS: allowed values preserved")


section("5. VERIFY ALL TEN NEGATIVE TESTS")

tests = test["negative_tests"]

require(
    record["negative_tests_passed"] == 10,
    "Recorded negative test count mismatch",
)
require(
    test["negative_tests_passed"] == 10,
    "CPU negative test count mismatch",
)
require(
    len(tests) == len(EXPECTED_TESTS),
    "Unexpected number of negative tests",
)
require(
    {item["name"] for item in tests} == EXPECTED_TESTS,
    "Unexpected negative test inventory",
)

for item in tests:
    require(
        item["status"] == "PASS"
        and item["rejected"] is True,
        "Unsafe input accepted: " + item["name"],
    )
    require(
        item["exception"] in ("TypeError", "ValueError"),
        "Unexpected rejection mechanism: " + item["name"],
    )
    print("PASS:", item["name"])

require(
    record["injected_oracle_fields_rejected_in_test"] is True,
    "Oracle-input rejection evidence missing",
)

print("PASS: all ten invalid inputs rejected")
print("NOTE: only this tested local boundary is verified")


section("6. VERIFY POLICY-SOURCE EVIDENCE")

call_path = record["policy_call_path_static_review"]

expected_methods = {
    "select_action",
    "predict_action_chunk",
    "prepare_images",
    "prepare_state",
    "forward",
}

require(
    set(call_path) == expected_methods,
    "Policy static method inventory incomplete",
)

for name, detail in call_path.items():
    require(
        isinstance(detail["line_number"], int)
        and detail["line_number"] > 0,
        "Missing policy method source location",
    )
    require(
        isinstance(detail["self_method_calls"], list),
        "Invalid static call inventory",
    )
    print("PASS: source interface", name)

for name in ("select_action", "predict_action_chunk"):
    calls = set(call_path[name]["self_method_calls"])

    require(
        {"_prepare_batch", "_get_action_chunk"}.issubset(calls),
        "Expected action-selection call interfaces absent",
    )

print("PASS: action-selection call interfaces identified")
print("NOTE: complete runtime call-chain verification pending")


section("7. VERIFY RESEARCH RESTRICTIONS")

require(
    record["input_allowlist_verified_in_isolated_test"] is True,
    "Test boundary was not verified",
)

for field in (
    "global_policy_input_enforcement_verified",
    "canonical_tokenizer_identity_verified",
    "complete_model_input_schema_verified",
    "checkpoint_architecture_compatibility_verified",
    "checkpoint_loaded",
    "model_constructed",
    "full_smolvla_inference_executed",
    "policy_actions_generated",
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
        "Research gate unexpectedly promoted",
    )

print("PASS: global enforcement UNVERIFIED")
print("PASS: checkpoint NOT LOADED")
print("PASS: policy inference NOT EXECUTED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("8. CREATE BLOCK 1 RESEARCH NOTE")

note = f"""# Day 36 Block 1 — Inference-Only Input Boundary

**Experiment recorded:** {record['execution_recorded_at']}

**Starting commit:** `{BASELINE}`

## Research Objective

Build and execute a local, fail-closed inference-input
boundary using actual SmolVLA CPU preprocessing of a
recorded LIBERO-Spatial observation.

The goal is to prevent unapproved fields such as expert
future actions, gold reasoning and reward information
from entering this tested inference payload.

## Recorded Source

- Dataset: LIBERO-Spatial TRAIN
- Episode: `{test['episode']}`
- Timestep: `{test['timestep']}`
- Two RGB camera observations
- Eight-dimensional robot state
- Recorded task instruction

Record-to-tensor continuity was verified in the tested
scope. Independent live task authenticity was not verified.

## Task-Metadata Correction

The original instruction is a nonempty string before
preprocessing.

The SmolVLA processor returns the task metadata as a
list containing the task text with a trailing newline.

Two initial experimental attempts incorrectly assumed
the processed `task` field would remain a nonempty string
or an identical string.

The final boundary validates the source instruction
before processing and excludes raw task metadata
after tokenization.

This resolves the representation mismatch without
weakening tensor-shape, dtype or oracle-field restrictions.

## Accepted Inference Tensors

| Tensor | Shape | Dtype |
|---|---|---|
| First RGB image | `[1,3,256,256]` | float32 |
| Second RGB image | `[1,3,256,256]` | float32 |
| Robot state | `[1,8]` | float32 |
| Language tokens | `[1,20]` | int64 |
| Language attention mask | `[1,20]` | bool |

The tested boundary retained exactly these five
tensors, preserved their values and excluded the
raw task metadata and processor default fields.

## Negative Tests

All ten negative tests passed by rejecting:

1. Gold-reasoning injection.
2. Future expert-action injection.
3. Populated action field.
4. Populated reward field.
5. Populated done field.
6. Missing robot state.
7. Invalid robot-state shape.
8. Invalid language-token dtype.
9. Nonfinite camera pixel.
10. Invalid attention-mask shape.

These are **ten local negative-test executions**,
not evidence of globally enforced restrictions.

## Action-Selection Interfaces

Static AST review identified these SmolVLA methods:

- `select_action`
- `predict_action_chunk`
- `prepare_images`
- `prepare_state`
- `forward`

The action-selection methods reference `_prepare_batch`
and `_get_action_chunk`.

A follow-up experiment must inspect their actual
input expectations and dataflow, including any image
padding masks and internal state/action transformations.

Static inspection does not establish runtime compatibility.

## Scientific Interpretation

This experiment verified one local CPU inference-input
allowlist using an actual processed LIBERO observation.

No SmolVLA policy was constructed.
No checkpoint tensor payload was loaded.
No full model inference was executed.
No robotic actions were generated.

## Scientific Gate Decision

- Real observation continuity: **VERIFIED IN TEST**
- CPU preprocessing: **EXECUTED**
- Five-tensor local allowlist: **VERIFIED IN TEST**
- Ten adversarial negative tests: **PASSED**
- Global policy input enforcement: **UNVERIFIED**
- Canonical tokenizer identity: **UNVERIFIED**
- Complete policy input schema: **UNVERIFIED**
- Checkpoint architecture compatibility: **UNVERIFIED**
- Full SmolVLA inference: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal availability: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Oracle-free runtime dataflow: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Evidence Integrity

- Experiment SHA-256: `{digest(ROOT / EXPERIMENT)}`
- Evidence SHA-256: `{digest(ROOT / EVIDENCE)}`

## Next Research Activity

Day 36 Block 2 should inspect the actual SmolVLA
model construction and checkpoint-loading requirements,
including the action-selection call chain.

Attempt unconditioned model inference only after
the architecture and memory requirements permit it.

Reasoning-adapter conditioning remains denied.
"""

note_path = ROOT / NOTE
note_path.parent.mkdir(parents=True, exist_ok=True)

with note_path.open("x", encoding="utf-8") as stream:
    stream.write(note.rstrip("\n") + "\n")

print("PASS: Block 1 research note saved")


section("9. VERIFY EXACTLY FOUR ARTIFACTS")

require(
    status() == {"?? " + name for name in ARTIFACTS},
    "Unexpected working-tree changes before commit: "
    + repr(sorted(status())),
)

for name in sorted(ARTIFACTS):
    path = ROOT / name
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Missing or invalid artifact: " + name,
    )
    print("PASS:", name)

print("PASS: exactly four research artifacts")
print("PASS: no unrelated changes")


section("10. STAGE AND COMMIT")

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(staged == ARTIFACTS, "Unexpected staged files")

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exact four-file staging allowlist")
print("PASS: Git whitespace validation")

run_git(
    "commit", "-m",
    "Day 36 Block 1: verify oracle-free local inference input boundary",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 1 committed")
print("Commit:", commit)


section("11. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Push synchronization failed",
)
require(not status(), "Working tree not clean")

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 36 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)

print("Actual CPU preprocessing: PASSED")
print("Local five-tensor input allowlist: PASSED")
print("Ten negative tests: PASSED")
print("Processed task metadata: LIST")
print("Raw task metadata in inference payload: NO")

print("Global inference enforcement: UNVERIFIED")
print("Checkpoint compatibility: UNVERIFIED")
print("Full SmolVLA inference: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 36 BLOCK 1 RESEARCH CLOSURE COMPLETE")
