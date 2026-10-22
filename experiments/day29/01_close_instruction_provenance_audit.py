"""Day 29 Block 1: instruction provenance audit and Git closure.

Documents local dataset and instruction consistency.
Does not claim independent authentication or enable training.
"""

from pathlib import Path
from datetime import datetime
import ast
import hashlib
import json
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.libero_bound_source import (
    DATA_ROOT,
    read_bound_train_sample,
)

BASELINE = "5322396"

SCRIPT = "experiments/day29/01_close_instruction_provenance_audit.py"
EVIDENCE = "outputs/day29/01_instruction_provenance_audit.json"
NOTE = "notes/day29_block1_instruction_provenance_audit.md"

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


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def sha256_text(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 29 BLOCK 1 — RESEARCH EVIDENCE AND GIT CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 28 baseline",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Local and remote-tracking branches differ",
)

require(
    git("config", "user.email") ==
    "yahyarimi01@gmail.com",
    "Unexpected Git author identity",
)

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    ) == {"?? " + SCRIPT},
    "Unexpected working-tree changes",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Day 28 closing commit verified")
print("PASS: repository synchronized")
print("PASS: clean research artifact scope")


section("1. VERIFY PREVIOUS RESEARCH GATES")

previous = json.loads(
    (
        ROOT /
        "outputs/day28/04_final_gate_review.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"] == "DAY28_EVIDENCE_REVIEW_PASSED",
    "Previous gate evidence not verified",
)

for name in ("G5", "G6", "G7"):
    require(
        previous["gates"][name] == "UNVERIFIED",
        name + " unexpectedly promoted",
    )

require(
    previous["training_readiness"] is False,
    "Training prematurely authorized",
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

print("PASS: Day 28 final gate evidence verified")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("2. VERIFY DATASET DIRECTORY ANCESTORS")

paths = list(reversed(DATA_ROOT.parents)) + [DATA_ROOT]

ancestor_records = []

for path in paths:
    info = path.lstat()

    require(
        stat.S_ISDIR(info.st_mode),
        "Non-directory ancestor: " + str(path),
    )

    require(
        not stat.S_ISLNK(info.st_mode),
        "Symlinked ancestor: " + str(path),
    )

    ancestor_records.append({
        "path": str(path),
        "device": info.st_dev,
        "inode": info.st_ino,
        "symlink": False,
    })

print(
    "PASS:",
    len(ancestor_records),
    "dataset directory ancestors inspected"
)
print("PASS: no symlinked ancestors observed")
print("NOTE: concurrent filesystem changes remain possible")


section("3. VERIFY ORIGINAL DAY 28 SOURCE RECORD")

block2 = json.loads(
    (
        ROOT /
        "outputs/day28/02_bound_hdf5_source_verification.json"
    ).read_text(encoding="utf-8")
)

require(
    block2["status"] == "BOUND_HDF5_SOURCE_TESTS_PASSED",
    "Descriptor-bound reader evidence invalid",
)

require(
    block2["manifest_split"] == "train",
    "Expected TRAIN split",
)

task_file = block2["task_file"]
episode = block2["episode_id"]
timestep = block2["timestep"]

dataset_path = DATA_ROOT / task_file
dataset_info = dataset_path.lstat()

require(
    stat.S_ISREG(dataset_info.st_mode),
    "Dataset source is not a regular file",
)

require(
    dataset_info.st_dev ==
    block2["opened_file_device_id"],
    "Dataset device differs from Day 28",
)

require(
    dataset_info.st_ino ==
    block2["opened_file_inode"],
    "Dataset inode differs from Day 28",
)

print("PASS: source file identity agrees with Day 28")
print("PASS: expected TRAIN episode selected")


section("4. VERIFY DESCRIPTOR-BOUND OBSERVATION AND INSTRUCTION")

sample = read_bound_train_sample(
    task_file,
    episode,
    timestep,
)

receipt = sample.receipt
metadata = sample.metadata_audit

require(
    receipt.split == "train",
    "Opened sample is not TRAIN",
)

require(
    receipt.episode_id == episode
    and receipt.timestep == timestep,
    "Opened sample identity mismatch",
)

require(
    receipt.device_id == dataset_info.st_dev
    and receipt.inode == dataset_info.st_ino,
    "Opened descriptor differs from selected source",
)

require(
    receipt.observation_sha256 ==
    block2["observation_sha256"],
    "Observation fingerprint differs from Day 28",
)

instruction = metadata.language_instruction

require(
    isinstance(instruction, str) and instruction.strip(),
    "Missing HDF5 language instruction",
)

require(
    metadata.original_metadata_authenticated is False,
    "Incorrect metadata authentication",
)

require(
    metadata.runtime_instruction_authenticated is False,
    "Incorrect runtime instruction authentication",
)

require(
    metadata.policy_instruction_authorized is False,
    "Instruction prematurely authorized",
)

print("PASS: descriptor-bound source receipt verified")
print("PASS: observation fingerprint agrees with Day 28")
print("PASS: instruction read from local HDF5 metadata")


section("5. VERIFY OFFLINE INSTRUCTION TEXT AGREEMENT")

accepted = json.loads(
    (
        ROOT /
        "outputs/day20/07_accepted_ground_truth_annotations.json"
    ).read_text(encoding="utf-8")
)

matches = [
    entry
    for entry in accepted["accepted_annotations"]
    if entry["packet_id"] ==
    "task00_demo_0_slot1_t0019"
]

require(
    len(matches) == 1,
    "Expected one approved reference annotation",
)

approved = matches[0]["language_instruction"]

require(
    instruction == approved,
    "HDF5 and approved annotation instruction mismatch",
)

instruction_sha256 = sha256_text(instruction)

require(
    instruction_sha256 == sha256_text(approved),
    "Instruction fingerprints inconsistent",
)

print("PASS: HDF5 and offline annotation text agree")
print("PASS: matching instruction SHA-256 confirmed")
print("NOTE: these are not independently authenticated sources")


section("6. VERIFY REASONING BOUNDARY FILES")

boundary_files = [
    "src/reasoning/inference_source_boundary.py",
    "src/reasoning/temporal_provenance.py",
    "src/reasoning/temporal_adapter_guard.py",
    "src/reasoning/libero_bound_source.py",
    "src/reasoning/bound_tensor_continuity.py",
]

source_hashes = {}

for relative in boundary_files:
    path = ROOT / relative

    require(path.is_file(), "Missing boundary: " + relative)

    ast.parse(
        path.read_text(encoding="utf-8")
    )

    source_hashes[relative] = sha256_file(path)

    print("PASS:", relative)

print("PASS: five existing reasoning source files inspected")


section("7. SAVE EXPERIMENT EVIDENCE")

execution_recorded_at = (
    datetime.now().astimezone().isoformat()
)

report = {
    "research_day": 29,
    "block": 1,
    "execution_recorded_at": execution_recorded_at,
    "baseline_commit": BASELINE,
    "status": "INSTRUCTION_PROVENANCE_AUDIT_PASSED",
    "dataset_root": str(DATA_ROOT),
    "dataset_ancestor_count": len(ancestor_records),
    "dataset_ancestors": ancestor_records,
    "symlinked_ancestors_observed": False,
    "concurrent_filesystem_mutation_eliminated": False,
    "task_file": task_file,
    "episode_id": episode,
    "timestep": timestep,
    "split": "train",
    "opened_file_device_id": receipt.device_id,
    "opened_file_inode": receipt.inode,
    "observation_sha256": receipt.observation_sha256,
    "problem_info_sha256": metadata.problem_info_sha256,
    "instruction_sha256": instruction_sha256,
    "instruction_matches_offline_annotation": True,
    "observations_and_metadata_read_from_same_opened_file": True,
    "original_dataset_authenticated": False,
    "physical_capture_time_verified": False,
    "independent_instruction_source_authenticated": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_integration_verified": False,
    "adapter_conditioning_authorized": False,
    "dataset_modified": False,
    "full_smolvla_loaded": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
    "source_sha256": source_hashes,
}

evidence_path = ROOT / EVIDENCE

require(
    not evidence_path.exists(),
    "Research evidence already exists",
)

evidence_path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: research evidence saved")


section("8. WRITE BLOCK 1 RESEARCH NOTE")

note = f"""# Day 29 Block 1 — Instruction Provenance Audit

**Execution recorded:** {execution_recorded_at}

**Starting Git commit:** `{BASELINE}`

## Objective

Evaluate local LIBERO source identity and the association
between current observations and HDF5 task instructions.

## Verified Findings

- Inspected {len(ancestor_records)} dataset directory ancestors.
- No symbolic-link ancestors were observed.
- The dataset file's device and inode match Day 28 evidence.
- Used the descriptor-bound reader to access TRAIN episode
  `{episode}` at timestep `{timestep}`.
- The observation fingerprint matches Day 28 evidence.
- Retrieved the language instruction from HDF5 `problem_info`.
- HDF5 instruction text exactly matches the approved
  offline annotation.
- Observation data and metadata were read through the
  same opened HDF5 file during the tested operation.

## Scientific Interpretation

These findings provide evidence of local source consistency.

Device/inode agreement, local digests, and matching
instruction strings do not independently authenticate
dataset acquisition or instruction provenance.

The approved offline annotation and HDF5 metadata may
derive from the same underlying dataset.

Checking directory ancestors does not eliminate
concurrent filesystem mutation or privileged substitution.

## Requirements for Block 2

- Define an observation-and-instruction consistency contract.
- Keep instructions as separately audited metadata.
- Reject substituted or mismatched instruction text.
- Reject mismatched episodes, timesteps and source receipts.
- Reject expert actions, future observations and gold labels.
- Keep unverified inference conditioning disabled.
- Do not treat self-computed hashes as external trust.

## Gate Decision

- Local source consistency: **VERIFIED WITHIN TESTED SCOPE**.
- HDF5/offline instruction text agreement: **VERIFIED**.
- Original dataset authenticity: **UNVERIFIED**.
- Runtime instruction provenance: **UNVERIFIED**.
- Non-oracle reasoning generator: **UNVERIFIED**.
- Global adapter integration: **UNVERIFIED**.
- Adapter conditioning: **DENIED**.
- G5/G6/G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.
- Learned training: **NOT PERFORMED**.

## Evidence

- `{EVIDENCE}`
- Evidence SHA-256: `{sha256_file(evidence_path)}`
"""

note_path = ROOT / NOTE

require(
    not note_path.exists(),
    "Research note already exists",
)

note_path.write_text(
    note.rstrip("\n") + "\n",
    encoding="utf-8",
)

print("PASS: Block 1 research note saved")


section("9. STAGE AND VALIDATE RESEARCH ARTIFACTS")

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    ) == {
        "?? " + relative for relative in ARTIFACTS
    },
    "Unexpected research artifact scope",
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
    "Staged artifact allowlist mismatch",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly three artifacts staged")
print("PASS: Git whitespace checks passed")


section("10. COMMIT BLOCK 1")

run_git(
    "commit",
    "-m",
    "Day 29 Block 1: audit instruction and dataset provenance",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 1 committed")
print("Commit:", commit)


section("11. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization failed",
)

require(
    not git("status", "--porcelain"),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 29 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)
print("Local instruction consistency: VERIFIED")
print("Original dataset authenticity: UNVERIFIED")
print("Runtime instruction provenance: UNVERIFIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Daily research reporting: PENDING AT BLOCK 4")

section("DAY 29 BLOCK 1 CLOSURE COMPLETE")
