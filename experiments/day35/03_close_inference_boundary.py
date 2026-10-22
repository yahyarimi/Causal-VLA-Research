"""Day 35 Block 3 — inference boundary research closure.

Validate recorded processor-output values, policy source
fingerprint, available memory, and scientific restrictions.
Write the research note, commit and push approved artifacts.

No policy construction, checkpoint loading, inference,
reasoning injection, optimizer creation, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "1f9e4e9"

AUDIT = "experiments/day35/03_audit_inference_boundary.py"
CLOSURE = "experiments/day35/03_close_inference_boundary.py"
EVIDENCE = "outputs/day35/03_inference_boundary_audit.json"
NOTE = "notes/day35_block3_inference_boundary.md"

ARTIFACTS = {AUDIT, CLOSURE, EVIDENCE, NOTE}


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
    subprocess.run(["git", *args], cwd=ROOT, check=True)


def status():
    return set(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def read_json(relative):
    path = ROOT / relative
    require(path.is_file() and not path.is_symlink(),
            "Missing research evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1048576), b""):
            h.update(part)
    return h.hexdigest()


def section(name):
    print("\n" + "=" * 68)
    print(name)
    print("=" * 68)


section("DAY 35 BLOCK 3 — RESEARCH EVIDENCE CLOSURE")

require(git("rev-parse", "--short", "HEAD") == BASELINE,
        "Unexpected Block 2 closing commit")
require(git("branch", "--show-current") == "main",
        "Expected main branch")
require(git("rev-parse", "HEAD") ==
        git("rev-parse", "origin/main"),
        "Repository not synchronized")
require(git("config", "user.email") == "yahyarimi01@gmail.com",
        "Unexpected Git author")
require(not git("diff", "--cached", "--name-only"),
        "Unexpected staged changes")

require(
    status() == {"?? " + name for name in (AUDIT, CLOSURE, EVIDENCE)},
    "Unexpected working-tree modifications: " + repr(sorted(status())),
)

require(not (ROOT / NOTE).exists(),
        "Research note already exists; refusing overwrite")

for name in (AUDIT, CLOSURE):
    ast.parse((ROOT / name).read_text(encoding="utf-8"))

print("PASS: Git baseline and author verified")
print("PASS: repository synchronized")
print("PASS: experiment and closure scripts parse")
print("PASS: exactly three expected untracked files")


section("1. VERIFY BLOCK 1 AND BLOCK 2 EVIDENCE")

b1 = read_json("outputs/day35/01_checkpoint_architecture_audit.json")
b2 = read_json("outputs/day35/02c_local_tokenizer_processor.json")

require(
    b1["status"] == "CHECKPOINT_ARCHITECTURE_METADATA_AUDIT_PASSED",
    "Block 1 evidence incomplete",
)
require(
    b2["status"] == "LOCAL_TOKENIZER_PROCESSOR_DIAGNOSTIC_COMPLETED",
    "Block 2 evidence incomplete",
)
require(b2["processor_execution_verified"] is True,
        "Previous CPU processor execution unverified")
require(b2["original_tokenizer_provenance_verified"] is False,
        "Tokenizer provenance incorrectly promoted")

for record in (b1, b2):
    require(record["optimizer_steps"] == 0,
            "Unexpected prior optimizer steps")
    require(record["adapter_conditioning_authorized"] is False,
            "Adapter authorization unexpectedly enabled")
    for gate in ("G5", "G6", "G7"):
        require(record["gates"][gate] == "UNVERIFIED",
                "Previous gate unexpectedly promoted")

print("PASS: checkpoint metadata evidence verified")
print("PASS: CPU processor execution evidence verified")
print("PASS: prior research restrictions preserved")


section("2. VERIFY BLOCK 3 EXPERIMENTAL EVIDENCE")

report = read_json(EVIDENCE)

require(report["research_day"] == 35 and report["block"] == 3,
        "Incorrect experiment identity")
require(report["baseline_commit"] == BASELINE,
        "Incorrect experiment baseline")
require(report["status"] == "INFERENCE_BOUNDARY_AUDIT_COMPLETED",
        "Inference boundary audit incomplete")

when = datetime.fromisoformat(report["execution_recorded_at"])
require(when.tzinfo is not None, "Experiment time lacks timezone")

source = Path(report["policy_source_path"])
require(source.is_file() and not source.is_symlink(),
        "Installed policy source unavailable")
require(digest(source) == report["policy_source_sha256"],
        "Installed SmolVLA source fingerprint changed")

access = report["static_policy_input_access"]
require(
    set(access) == {
        "prepare_images",
        "prepare_state",
        "predict_action_chunk",
        "select_action",
        "forward",
    },
    "Policy method inventory incomplete",
)

print("PASS: original experiment timestamp verified")
print("PASS: installed policy source fingerprint retained")
print("PASS: five policy methods statically inspected")


section("3. VERIFY ADDITIONAL PROCESSOR FIELDS")

diag = report["cpu_processor_diagnostic"]

require(
    diag["status"] == "CPU_OUTPUT_PROVENANCE_DIAGNOSTIC_COMPLETED",
    "CPU diagnostic incomplete",
)

required_inputs = {
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
    "task",
}

require(
    set(diag["supplied_input_keys"]) == required_inputs,
    "Original input was not observation and task only",
)

expected = {
    "action": ("NoneType", True, False),
    "info": ("dict", False, False),
    "next.done": ("bool", False, False),
    "next.reward": ("float", False, False),
    "next.truncated": ("bool", False, False),
}

require(
    set(diag["additional_output_keys"]) == set(expected),
    "Unexpected additional processor fields",
)
require(diag["extra_keys_supplied_as_input"] == [],
        "Additional fields were supplied as source inputs")

summaries = diag["additional_output_summaries"]

for name, (kind, is_none, has_data) in expected.items():
    item = summaries[name]

    require(item["type"] == kind,
            "Unexpected field type: " + name)
    require(item["is_none"] is is_none,
            "Unexpected None status: " + name)
    require(item["contains_data"] is has_data,
            "Unexpected populated field: " + name)

    if name == "next.reward":
        require(item["value"] == 0.0,
                "Unexpected reward default")
    elif name in ("next.done", "next.truncated"):
        require(item["value"] is False,
                "Unexpected boolean default")

    print("PASS: tested processor default", name, "=", item)

require(report["extra_fields_in_source_input"] is False,
        "Source input contained extra fields")
require(report["extra_fields_origin_fully_traced"] is False,
        "Field origin prematurely verified")
require(
    report["extra_fields_consumption_by_policy_verified"] is False,
    "Policy consumption prematurely verified",
)

print("PASS: tested extra fields were empty/default-valued")
print("PASS: original observation-only input contained no extras")
print("NOTE: full runtime dataflow and provenance remain unverified")


section("4. VERIFY HOST AND GPU MEMORY EVIDENCE")

memory = report["host_memory_bytes"]

require(memory["MemTotal"] > 0,
        "Host total RAM unavailable")
require(0 < memory["MemAvailable"] <= memory["MemTotal"],
        "Host available RAM invalid")

gpu = report["gpu_memory"]
require(gpu["status"] == "PASS",
        "GPU memory measurement unsuccessful")

print(
    "Host available MiB:",
    round(memory["MemAvailable"] / 1048576),
)
print("GPU measurement:", gpu["raw_measurement"])
print("NOTE: full model memory feasibility remains unverified")


section("5. VERIFY SCIENTIFIC RESTRICTIONS")

for field in (
    "extra_fields_origin_fully_traced",
    "extra_fields_consumption_by_policy_verified",
    "model_memory_feasibility_verified",
    "canonical_tokenizer_identity_verified",
    "checkpoint_architecture_compatibility_verified",
    "model_constructed",
    "checkpoint_loaded",
    "policy_inference_executed",
    "policy_actions_generated",
    "full_policy_input_schema_verified",
    "non_oracle_reasoning_generator_verified",
    "live_causal_availability_verified",
    "runtime_instruction_authenticated",
    "oracle_free_runtime_dataflow_verified",
    "global_adapter_enforcement_verified",
    "adapter_conditioning_authorized",
    "training_performed",
    "training_readiness",
):
    require(report[field] is False,
            "Unsupported scientific claim: " + field)

require(report["optimizer_steps"] == 0,
        "Unexpected optimizer steps")

for gate in ("G5", "G6", "G7"):
    require(report["gates"][gate] == "UNVERIFIED",
            "Research gate unexpectedly promoted")

print("PASS: checkpoint loading NOT PERFORMED")
print("PASS: policy inference NOT EXECUTED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("6. CREATE BLOCK 3 RESEARCH NOTE")

note = f"""# Day 35 Block 3 — SmolVLA Inference Boundary Audit

**Experiment time:** {report['execution_recorded_at']}

**Starting commit:** `{BASELINE}`

## Research objective

Investigate additional processor outputs, inspect the installed
SmolVLA input-access methods, and assess available host/GPU
memory before attempting any model loading or inference.

## Observed processor inputs

The CPU experiment supplied only:

- `observation.images.image`
- `observation.images.image2`
- `observation.state`
- `task`

The task string came from a recorded LIBERO diagnostic
example, not an authenticated live robot task.

## Additional processor outputs

| Field | Observed value |
|---|---|
| `action` | `None` |
| `info` | `{{}}` |
| `next.done` | `False` |
| `next.reward` | `0.0` |
| `next.truncated` | `False` |

The original input did **not** contain these fields.
They appeared after CPU preprocessing.

In this tested case, no recorded expert future action,
task-success label or future reward value was supplied.

**Scientific qualification:** This does not establish the
creation point of each default or whether all inference
paths ignore these fields. Full runtime dataflow and
provenance remain unverified.

## Static policy inspection

Inspected the methods:

- `prepare_images`
- `prepare_state`
- `predict_action_chunk`
- `select_action`
- `forward`

The policy source accesses camera observations, state,
language tokens and attention masks through its methods.

The training-oriented `forward` method also references
the action input. This is not proof that `select_action`
consumes the same fields.

Before inference, establish the selected action-generation
call chain and construct an explicit policy input allowlist.

Static source inspection is not dynamic call tracing.

## Available computational memory

Host available memory:
**{round(memory['MemAvailable'] / 1048576)} MiB**

GPU memory measurement:
`{gpu['raw_measurement']}`

The local model checkpoint was previously measured
at approximately 1.13 GiB.

These figures do not verify that checkpoint construction,
loading, image processing, and model activations fit
within the GPU memory budget.

## Scientific gate decision

- CPU preprocessing execution: **VERIFIED**
- Tested extra-field default values: **VERIFIED**
- Extra-field source input absence: **VERIFIED**
- Full extra-field provenance: **UNVERIFIED**
- Policy use of extra fields: **UNVERIFIED**
- Full policy input schema: **UNVERIFIED**
- Canonical tokenizer identity: **UNVERIFIED**
- Model memory feasibility: **UNVERIFIED**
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

## Evidence fingerprints

- Original audit: `{digest(ROOT / AUDIT)}`
- Experimental evidence: `{digest(ROOT / EVIDENCE)}`
- Installed SmolVLA policy: `{report['policy_source_sha256']}`

## Next research steps

1. Define and test an inference-only feature allowlist.
2. Verify the actual `select_action` / `predict_action_chunk`
   data dependencies without using expert future actions.
3. Check checkpoint-to-architecture loading compatibility
   under a carefully bounded memory plan.
4. Preserve separate verification requirements for genuine
   non-oracle reasoning and adapter authorization.
"""

path = ROOT / NOTE
path.parent.mkdir(parents=True, exist_ok=True)

with path.open("x", encoding="utf-8") as stream:
    stream.write(note)

print("PASS: Block 3 research note saved")


section("7. VALIDATE, COMMIT AND PUSH")

require(
    status() == {"?? " + name for name in ARTIFACTS},
    "Unexpected working-tree modifications before commit",
)

for name in sorted(ARTIFACTS):
    path = ROOT / name
    require(path.is_file() and path.stat().st_size > 0,
            "Invalid research artifact: " + name)
    print("PASS:", name)

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)
require(staged == ARTIFACTS,
        "Unexpected staged files")

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

run_git(
    "commit", "-m",
    "Day 35 Block 3: audit SmolVLA inference input boundary"
)

commit = git("rev-parse", "--short", "HEAD")
print("PASS: Block 3 committed:", commit)

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository synchronization failed",
)
require(not status(), "Working tree not clean")

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 35 BLOCK 3 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: PENDING")
print("Commit:", commit)

print("Tested processor extra values: DEFAULT/EMPTY")
print("Original input contains extra fields: NO")
print("Extra-field provenance fully traced: NO")
print("Inference input allowlist: NOT YET VERIFIED")
print("Checkpoint loading: NOT PERFORMED")
print("Full SmolVLA inference: NOT EXECUTED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 35 BLOCK 3 RESEARCH CLOSURE COMPLETE")
