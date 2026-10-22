"""Day 31 Block 1: instruction-acquisition audit and Git closure.

Rechecks tracked Python sources and real local LIBERO evidence.
Distinguishes consistency from independently trusted provenance.

No model loading, adapter injection, or training.
"""

from pathlib import Path
from collections import Counter
from datetime import datetime
import ast
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.bound_instruction_contract import (
    read_local_observation_instruction,
    verify_local_observation_instruction,
)

BASELINE = "bb1de85"

SCRIPT = "experiments/day31/01_close_instruction_acquisition_audit.py"
EVIDENCE = "outputs/day31/01_instruction_acquisition_audit.json"
NOTE = "notes/day31_block1_instruction_acquisition_audit.md"

ARTIFACTS = {SCRIPT, EVIDENCE, NOTE}

SEARCH_TERMS = (
    "language_instruction",
    "problem_info",
    "metadata_source",
    "runtime_instruction_authenticated",
    "policy_instruction_authorized",
    "task_instruction",
    "instruction_source",
    "read_bound_train_sample",
    "read_local_observation_instruction",
)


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
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def run_git(*args):
    subprocess.run(["git", *args], cwd=ROOT, check=True)


def load_json(relative):
    path = ROOT / relative
    require(path.is_file(), f"Missing evidence: {relative}")
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_text(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            digest.update(chunk)
    return digest.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 31 BLOCK 1 — INSTRUCTION ACQUISITION AUDIT CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 30 baseline",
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
    "Unexpected working-tree changes",
)
require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged files",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

print("PASS: Day 30 closing commit verified")
print("PASS: repository synchronized")
print("PASS: exact artifact scope verified")


section("1. VERIFY PREVIOUS RESEARCH GATES")

day30 = load_json("outputs/day30/04_final_gate_review.json")

require(
    day30["status"] == "DAY30_EVIDENCE_REVIEW_PASSED",
    "Day 30 review incomplete",
)
require(
    day30["central_deny_by_default_boundary_implemented"] is True,
    "Adapter boundary evidence missing",
)
require(
    day30["cpu_negative_authorization_tests_passed"] == 18,
    "CPU test evidence mismatch",
)
require(
    day30["cuda_negative_authorization_tests_passed"] == 23,
    "CUDA test evidence mismatch",
)
require(
    day30["training_readiness"] is False,
    "Training prematurely authorized",
)
require(
    day30["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        day30["gates"][gate] == "UNVERIFIED",
        f"{gate} unexpectedly promoted",
    )

print("PASS: Day 30 final evidence verified")
print("PASS: centralized authorization remains deny-by-default")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("2. VERIFY DAY 29 INSTRUCTION EVIDENCE")

b1 = load_json(
    "outputs/day29/01_instruction_provenance_audit.json"
)
b2 = load_json(
    "outputs/day29/02_instruction_contract_verification.json"
)
b3 = load_json(
    "outputs/day29/03_instruction_tensor_gpu.json"
)

require(
    b1["status"] == "INSTRUCTION_PROVENANCE_AUDIT_PASSED",
    "Prior provenance audit incomplete",
)
require(
    b2["status"] == "LOCAL_INSTRUCTION_CONTRACT_TESTS_PASSED",
    "Prior instruction contract incomplete",
)
require(
    b3["status"] == "INSTRUCTION_TENSOR_GPU_TESTS_PASSED",
    "Prior tensor verification incomplete",
)
require(
    b1["instruction_matches_offline_annotation"] is True,
    "Prior instruction agreement missing",
)
require(
    b2["negative_tests_passed"] == 25,
    "Prior contract test count mismatch",
)
require(
    b3["negative_tests_passed"] == 21,
    "Prior tensor test count mismatch",
)

print("PASS: previous instruction consistency evidence")
print("PASS: Day 29 contract and tensor tests verified")


section("3. REPEAT TRACKED-SOURCE INSTRUCTION INVENTORY")

# Scan committed Python files only so the newly created
# Day 31 closure script does not inflate historical counts.
tracked = subprocess.check_output(
    ["git", "ls-files", "-z", "--", "src", "experiments"],
    cwd=ROOT,
).split(b"\0")

files = [
    ROOT / path.decode("utf-8")
    for path in tracked
    if path.endswith(b".py")
]

counts = Counter()
parse_failures = []
source_files_inspected = 0
examples = []

for path in sorted(files):
    relative = str(path.relative_to(ROOT))

    require(
        path.is_file() and not path.is_symlink(),
        f"Tracked source missing or symlinked: {relative}",
    )

    try:
        source = path.read_text(encoding="utf-8")
        ast.parse(source)
    except (UnicodeError, SyntaxError) as error:
        parse_failures.append({
            "file": relative,
            "error": str(error),
        })
        continue

    source_files_inspected += 1

    for number, line in enumerate(source.splitlines(), 1):
        found = [term for term in SEARCH_TERMS if term in line]

        for term in found:
            counts[term] += 1

        if found and len(examples) < 20:
            examples.append({
                "file": relative,
                "line": number,
                "terms": found,
            })

require(
    not parse_failures,
    "Tracked Python source parsing failures detected",
)
require(
    source_files_inspected >= 220,
    "Unexpectedly narrow source inventory",
)

print("PASS: tracked Python files inspected:", source_files_inspected)
print("PASS: zero parsing failures")

for term in SEARCH_TERMS:
    print(f"{term}: {counts[term]}")

print(
    "NOTE: textual source matching cannot prove "
    "complete runtime data-flow coverage"
)


section("4. VERIFY REAL LIBERO INSTRUCTION AGAIN")

record = read_local_observation_instruction(
    b1["task_file"],
    b1["episode_id"],
    b1["timestep"],
)

decision = verify_local_observation_instruction(record)

require(
    decision["local_instruction_consistency"] is True,
    "Instruction inconsistent with local HDF5",
)
require(
    decision["local_observation_consistency"] is True,
    "Observation inconsistent with local HDF5",
)
require(
    decision["runtime_instruction_authenticated"] is False,
    "Runtime authenticity incorrectly claimed",
)
require(
    decision["adapter_conditioning_authorized"] is False,
    "Adapter conditioning incorrectly authorized",
)

instruction = record.metadata_audit.language_instruction
instruction_hash = sha256_text(instruction)

require(
    instruction_hash == b1["instruction_sha256"],
    "Instruction fingerprint differs from prior evidence",
)
require(
    record.source_receipt.observation_sha256 ==
    b1["observation_sha256"],
    "Observation fingerprint differs from prior evidence",
)
require(
    record.local_binding_sha256 == b2["local_binding_sha256"],
    "Local binding differs from prior evidence",
)

print("PASS: real LIBERO TRAIN instruction rechecked")
print("Episode:", b1["episode_id"])
print("Timestep:", b1["timestep"])
print("Instruction SHA-256:", instruction_hash)
print("PASS: local instruction and observation continuity")
print("PASS: runtime instruction remains UNVERIFIED")


section("5. RECORD TRUST-CLASSIFICATION BOUNDARIES")

trust_levels = [
    {
        "level": "L0",
        "source": "caller_supplied_text",
        "interpretation": "No independent provenance",
        "runtime_authenticated": False,
    },
    {
        "level": "L1",
        "source": "local_hdf5_metadata",
        "interpretation": "Local consistency only",
        "runtime_authenticated": False,
    },
    {
        "level": "L2",
        "source": "offline_approved_annotation",
        "interpretation": "Reference agreement, not runtime authentication",
        "runtime_authenticated": False,
    },
    {
        "level": "L3",
        "source": "externally_authenticated_source",
        "interpretation": "Required evidence not established",
        "runtime_authenticated": False,
    },
    {
        "level": "L4",
        "source": "current_runtime_instruction",
        "interpretation": "Runtime origin not authenticated",
        "runtime_authenticated": False,
    },
    {
        "level": "L5",
        "source": "authorized_reasoning_conditioning",
        "interpretation": "Denied under current policy",
        "runtime_authenticated": False,
    },
]

for level in trust_levels:
    print(
        level["level"],
        level["source"],
        "—",
        level["interpretation"],
    )

print("PASS: no self-asserted provenance promoted to authentication")


section("6. SAVE BLOCK 1 RESEARCH EVIDENCE")

recorded_at = datetime.now().astimezone().isoformat()

report = {
    "research_day": 31,
    "block": 1,
    "execution_recorded_at": recorded_at,
    "baseline_commit": BASELINE,
    "status": "INSTRUCTION_ACQUISITION_AUDIT_PASSED",
    "method": "tracked Python AST/text audit and real HDF5 reread",
    "tracked_python_files_inspected": source_files_inspected,
    "source_parse_failures": parse_failures,
    "source_reference_counts": dict(counts),
    "source_reference_examples": examples,
    "source_task_file": b1["task_file"],
    "source_episode": b1["episode_id"],
    "source_timestep": b1["timestep"],
    "split": "train",
    "instruction_sha256": instruction_hash,
    "observation_sha256":
        record.source_receipt.observation_sha256,
    "local_binding_sha256": record.local_binding_sha256,
    "local_instruction_consistency": True,
    "local_observation_consistency": True,
    "trust_levels": trust_levels,
    "external_acquisition_evidence_verified": False,
    "original_dataset_authenticated": False,
    "independent_instruction_origin_verified": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_enforcement_verified": False,
    "adapter_conditioning_authorized": False,
    "runtime_dataflow_inventory_proven_complete": False,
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
}

require(
    not (ROOT / EVIDENCE).exists(),
    "Block 1 evidence already exists",
)

(ROOT / EVIDENCE).write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: Block 1 structured evidence saved")


section("7. SAVE BLOCK 1 RESEARCH NOTE")

note = f"""# Day 31 Block 1 — Instruction Acquisition and Provenance Audit

**Execution recorded:** {recorded_at}

**Starting commit:** `{BASELINE}`

## Research Objective

Audit task-instruction acquisition in the LIBERO-based VLA
research pipeline. Distinguish local instruction consistency
from independent instruction provenance and runtime authenticity.

## Source Audit

- Tracked Python files inspected: **{source_files_inspected}**
- Python parsing failures: **0**
- Reviewed HDF5 metadata, local instruction contract,
  tensor bridge, temporal provenance and adapter authorization.
- Textual references provide an inventory, not a proof of
  complete runtime data-flow coverage.

## Real Dataset Verification

- Split: **TRAIN**
- Episode: **{b1['episode_id']}**
- Timestep: **{b1['timestep']}**
- Local instruction SHA-256: `{instruction_hash}`
- Observation fingerprint consistent with Day 29.
- Local observation–instruction binding consistent with Day 29.
- Local HDF5 instruction reread succeeded.

## Trust Classification

- **L0:** Caller-supplied text — unauthenticated.
- **L1:** Local HDF5 metadata — locally consistent only.
- **L2:** Offline approved annotation — reference agreement only.
- **L3:** Independent external acquisition evidence — unverified.
- **L4:** Actual runtime instruction origin — unverified.
- **L5:** Authorized reasoning conditioning — denied.

An exact match between local HDF5 metadata and an offline
annotation does not authenticate the instruction assigned to
a current robot episode.

Self-computed SHA-256 fingerprints are local consistency
evidence, not independent source attestations.

## Requirements for Block 2

1. Define explicit instruction source classifications.
2. Bind diagnostic instruction claims to source and episode.
3. Reject substituted instructions and mismatched receipts.
4. Reject caller assertions of trusted provenance.
5. Keep offline gold labels separate from runtime inputs.
6. Require independent acquisition evidence before authentication.
7. Preserve centralized adapter fail-closed authorization.
8. Avoid modifying historical research evidence.

## Gate Decision

- Local instruction consistency: **VERIFIED WITHIN TESTED SCOPE**
- Original dataset authenticity: **UNVERIFIED**
- Independent instruction origin: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Non-oracle reasoning source: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Evidence

- `{EVIDENCE}`
- Evidence SHA-256: `{sha256_file(ROOT / EVIDENCE)}`
"""

require(
    not (ROOT / NOTE).exists(),
    "Research note already exists",
)

(ROOT / NOTE).write_text(
    note.rstrip("\n") + "\n",
    encoding="utf-8",
)

print("PASS: research note saved")


section("8. VALIDATE ARTIFACTS AND GIT SCOPE")

expected_status = {"?? " + item for item in ARTIFACTS}

require(
    git_status() == expected_status,
    "Unexpected working-tree changes: "
    + repr(sorted(git_status())),
)

for relative in sorted(ARTIFACTS):
    path = ROOT / relative
    require(
        path.is_file() and path.stat().st_size > 0,
        "Missing or empty research artifact: " + relative,
    )
    print("PASS:", relative)

print("PASS: three research artifacts verified")
print("PASS: no unrelated repository modifications")


section("9. STAGE AND COMMIT BLOCK 1")

run_git("add", "--", *sorted(ARTIFACTS))

require(
    set(
        git("diff", "--cached", "--name-only").splitlines()
    ) == ARTIFACTS,
    "Staged artifact allowlist mismatch",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly three artifacts staged")
print("PASS: Git whitespace checks passed")

run_git(
    "commit",
    "-m",
    "Day 31 Block 1: audit task instruction acquisition provenance",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 1 committed")
print("Commit:", commit)


section("10. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization failed",
)

require(
    not git_status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 31 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)
print("Local instruction consistency: VERIFIED")
print("Independent instruction origin: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 31 BLOCK 1 CLOSURE COMPLETE")
