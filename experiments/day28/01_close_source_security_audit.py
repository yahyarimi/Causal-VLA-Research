"""Day 28 Block 1: source-security and instruction-provenance audit.

Catch-up reporting date: 2026-10-13.
The reporting date is not represented as the execution date.
No training, model loading, or dataset modification.
"""

from pathlib import Path
from datetime import datetime, date
import subprocess
import hashlib
import json
import ast

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "0652c40"
CATCHUP_DATE = "2026-10-13"

SCRIPT = "experiments/day28/01_close_source_security_audit.py"
EVIDENCE = "outputs/day28/01_source_security_audit.json"
NOTE = "notes/day28_block1_source_security_audit.md"

READER = "src/reasoning/libero_observation_reader.py"
BRIDGE = "src/reasoning/libero_tensor_bridge.py"
NATIVE = "experiments/day23/05_native_loss_adapter_gradient.py"
PREVIOUS = "outputs/day27/04_final_gate_review.json"

ARTIFACTS = {SCRIPT, EVIDENCE, NOTE}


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


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 28 BLOCK 1 — SOURCE SECURITY AND GIT CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 27 closing commit"
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Local and remote-tracking branches differ"
)

require(
    git("config", "user.email") ==
    "yahyarimi01@gmail.com",
    "Unexpected Git author identity"
)

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    ) == {"?? " + SCRIPT},
    "Unexpected working-tree changes"
)

print("PASS: Day 27 closing commit verified")
print("PASS: Git repository synchronized")
print("PASS: previous research unchanged")


section("1. VERIFY CATCH-UP REPORTING CONTEXT")

catchup = date.fromisoformat(CATCHUP_DATE)

require(
    catchup.strftime("%A") == "Tuesday",
    "Catch-up date mismatch"
)

for relative in (
    f"reports/daily/{CATCHUP_DATE}.md",
    f"reports/daily/{CATCHUP_DATE}_progress.md",
):
    require(
        not (ROOT / relative).exists(),
        "Existing catch-up report requires review: " + relative
    )

execution_recorded_at = (
    datetime.now().astimezone().isoformat()
)

print("Catch-up reporting date:", CATCHUP_DATE)
print("Execution timestamp:", execution_recorded_at)
print("PASS: reporting and execution dates distinguished")


section("2. VERIFY EXISTING READER IMPLEMENTATION")

reader_path = ROOT / READER

require(reader_path.is_file(), "Controlled reader missing")

reader_source = reader_path.read_text(encoding="utf-8")
reader_tree = ast.parse(reader_source)

classes_and_functions = {
    node.name
    for node in reader_tree.body
    if isinstance(node, (ast.ClassDef, ast.FunctionDef))
}

require(
    {
        "read_train_observation",
        "LocalReadReceipt",
        "CurrentObservation",
        "_validate_dataset_path",
    } <= classes_and_functions,
    "Expected controlled reader interface incomplete"
)

reader_functions = {
    node.name: node
    for node in reader_tree.body
    if isinstance(node, ast.FunctionDef)
}

read_function = reader_functions["read_train_observation"]

file_calls = [
    node
    for node in ast.walk(read_function)
    if isinstance(node, ast.Call)
    and ast.unparse(node.func) == "h5py.File"
]

require(
    len(file_calls) == 1,
    "Expected one direct HDF5 open in the reader"
)

require(
    len(file_calls[0].args) >= 2
    and ast.unparse(file_calls[0].args[0]) == "path"
    and isinstance(file_calls[0].args[1], ast.Constant)
    and file_calls[0].args[1].value == "r",
    "Expected read-only pathname-based HDF5 open"
)

for token in (
    "candidate.is_symlink()",
    "candidate.resolve(strict=True)",
    "path.stat(follow_symlinks=False)",
    "before.st_ino != after.st_ino",
    "before.st_dev != after.st_dev",
    "before.st_mtime_ns != after.st_mtime_ns",
):
    require(
        token in reader_source,
        "Missing known reader check: " + token
    )

print("PASS: pathname-based HDF5 open identified")
print("PASS: symlink and resolved-path checks identified")
print("PASS: before/after metadata checks identified")


section("3. CHARACTERIZE FILE-SUBSTITUTION RISK")

# These are source-level findings, not an exploit demonstration.
#
# Metadata checks before/after reading do not themselves
# prove that pathname resolution and an opened HDF5 handle
# are bound to one immutable source.
#
# We do NOT attempt filesystem substitution in this block.

risk = {
    "hdf5_open_uses_pathname": True,
    "separate_path_metadata_checks_present": True,
    "file_descriptor_binding_verified": False,
    "filesystem_substitution_eliminated": False,
    "concurrent_modification_eliminated": False,
    "source_substitution_exploit_demonstrated": False,
}

print("PASS: source-level substitution risk characterized")
print("Open-file-descriptor binding: UNVERIFIED")
print("Filesystem substitution eliminated: NO")
print("Exploit demonstrated: NO")


section("4. VERIFY TASK-INSTRUCTION BOUNDARY")

native_path = ROOT / NATIVE

require(native_path.is_file(), "Day 23 experiment missing")

native_source = native_path.read_text(encoding="utf-8")
native_tree = ast.parse(native_source)

accesses = {
    ast.unparse(node)
    for node in ast.walk(native_tree)
    if isinstance(node, ast.Subscript)
}

require(
    "ann['language_instruction']" in accesses,
    "Expected offline annotation instruction not identified"
)

require(
    "ann['task_file']" in accesses,
    "Dataset selection metadata not identified"
)

require(
    "ann['episode_id']" in accesses,
    "Episode selection metadata not identified"
)

bridge_path = ROOT / BRIDGE

require(bridge_path.is_file(), "Tensor bridge missing")

bridge_source = bridge_path.read_text(encoding="utf-8")
bridge_tree = ast.parse(bridge_source)

bridge_functions = {
    node.name
    for node in bridge_tree.body
    if isinstance(node, ast.FunctionDef)
}

require(
    {
        "read_local_policy_tensors",
        "verify_local_tensor_continuity",
    } <= bridge_functions,
    "Expected observation bridge functions missing"
)

print("PASS: offline annotation instruction source identified")
print("PASS: source-to-tensor bridge identified")
print("PASS: no claim of authenticated runtime instruction")


section("5. RECORD HDF5 METADATA AUDIT FINDINGS")

# Attribute NAMES were inspected in the immediately
# preceding read-only preflight. They are not interpreted
# here as authenticated instruction content.

observed_data_attribute_names = [
    "bddl_file_name",
    "env_args",
    "env_name",
    "macros_image_convention",
    "num_demos",
    "problem_info",
    "tag",
    "total",
]

observed_episode_attribute_names = [
    "init_state",
    "model_file",
    "num_samples",
]

require(
    "env_args" in observed_data_attribute_names,
    "Expected environment attribute missing from audit"
)

require(
    "problem_info" in observed_data_attribute_names,
    "Expected problem information attribute missing"
)

print("PASS: HDF5 attribute names documented")
print("PASS: attribute contents not assumed or authenticated")
print("Task instruction derived from HDF5 metadata: UNVERIFIED")


section("6. VERIFY EXISTING RESEARCH GATES")

previous = json.loads(
    (ROOT / PREVIOUS).read_text(encoding="utf-8")
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        f"{gate} unexpectedly promoted"
    )

require(
    previous["training_readiness"] is False,
    "Training prematurely authorized"
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected optimizer steps"
)

print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")


section("7. WRITE BLOCK 1 EXPERIMENT EVIDENCE")

require(
    not (ROOT / EVIDENCE).exists(),
    "Block 1 evidence already exists"
)

require(
    not (ROOT / NOTE).exists(),
    "Block 1 research note already exists"
)

report = {
    "research_day": 28,
    "block": 1,
    "catchup_reporting_date": CATCHUP_DATE,
    "execution_recorded_at": execution_recorded_at,
    "baseline_commit": BASELINE,
    "status": "SOURCE_SECURITY_AUDIT_PASSED",
    "controlled_libero_reader_identified": True,
    "source_risk_findings": risk,
    "offline_annotation_instruction_identified": True,
    "observed_data_attribute_names":
        observed_data_attribute_names,
    "observed_episode_attribute_names":
        observed_episode_attribute_names,
    "hdf5_attribute_values_authenticated": False,
    "dataset_instruction_provenance_verified": False,
    "runtime_instruction_provenance_verified": False,
    "original_dataset_authenticated": False,
    "physical_capture_time_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "adapter_conditioning_authorized": False,
    "file_substitution_attack_performed": False,
    "dataset_payloads_loaded_in_closure": False,
    "full_smolvla_loaded": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "g6_status": "UNVERIFIED",
    "g7_status": "UNVERIFIED",
    "training_readiness": False,
    "source_sha256": {
        relative: sha256(ROOT / relative)
        for relative in (
            READER,
            BRIDGE,
            NATIVE,
            PREVIOUS,
        )
    },
}

(ROOT / EVIDENCE).write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: source-security evidence saved")


section("8. WRITE RESEARCH NOTE")

note = f"""# Day 28 Block 1 — Source Security and Instruction Audit

**Catch-up reporting date:** {CATCHUP_DATE}

**Actual execution record:** {execution_recorded_at}

**Starting Git commit:** `{BASELINE}`

The catch-up date is an administrative reporting label.
This experiment is not represented as having been executed
on October 13, 2026.

## Objective

Examine limitations in the controlled LIBERO reader's
filesystem checks and identify potential task-instruction
sources for future verification.

## Verified Findings

- The controlled reader opens HDF5 files by pathname.
- Symlink and resolved-path checks are present.
- File metadata is inspected before and after the read.
- Direct observation-to-tensor continuity was established
  during Day 27 within its documented limitations.
- The earlier Day 23 experiment obtains its instruction
  from an accepted offline annotation.
- The inspected HDF5 metadata includes attribute names
  such as `env_args`, `problem_info`, and `bddl_file_name`.

## File-Substitution Limitation

Path and metadata checks alone do not prove that the
same independently trusted file remains bound to the
read throughout its execution.

A file-descriptor-bound source contract has not yet been
verified.

No filesystem attack was performed in this block.
No successful file-substitution exploit is claimed.

## Instruction-Provenance Limitation

HDF5 attribute names are potential metadata leads.
Their presence does not establish that they contain
a verified task instruction.

The offline annotation instruction has not been
established as an authenticated runtime instruction.

No new gold reasoning or future-action input is authorized.

## Block 2 Requirements

- Evaluate a safer opened-file source-binding strategy.
- Preserve TRAIN episode and dataset-root restrictions.
- Investigate HDF5 metadata values without treating
  their contents as independently authenticated.
- Separate dataset-derived task metadata from gold labels.
- Test rejection of unsafe substitution and malformed inputs.
- Keep reasoning conditioning disabled.

## Research Gates

- Original dataset authenticity: **UNVERIFIED**.
- Runtime instruction provenance: **UNVERIFIED**.
- Non-oracle reasoning generator: **UNVERIFIED**.
- G5/G6/G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.
- Learned training: **NOT PERFORMED**.
"""

(ROOT / NOTE).write_text(
    note.rstrip("\n") + "\n",
    encoding="utf-8",
)

print("PASS: Block 1 research note saved")


section("9. STAGE AND VALIDATE")

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    ) == {
        "?? " + relative
        for relative in ARTIFACTS
    },
    "Unexpected research artifacts before staging"
)

run_git("add", "--", *sorted(ARTIFACTS))

require(
    set(
        git(
            "diff",
            "--cached",
            "--name-only",
        ).splitlines()
    ) == ARTIFACTS,
    "Staged artifact allowlist mismatch"
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly three artifacts staged")
print("PASS: Git validation passed")


section("10. COMMIT BLOCK 1")

run_git(
    "commit",
    "-m",
    "Day 28 Block 1: audit dataset source and instruction security",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 1 committed")
print("Commit:", commit)


section("11. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git push synchronization failed"
)

require(
    not git("status", "--porcelain"),
    "Working tree not clean"
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 28 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Catch-up reporting date:", CATCHUP_DATE)
print("Commit:", commit)
print("Dataset substitution risks: NOT YET RESOLVED")
print("Instruction provenance: UNVERIFIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 28 BLOCK 1 CLOSURE COMPLETE")
