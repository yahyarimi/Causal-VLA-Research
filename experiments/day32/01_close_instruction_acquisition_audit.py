"""Day 32 Block 1: instruction-acquisition audit closure.

Reproduces the read-only tracked-source inventory, checks the
Day 31 baseline, records evidence limitations, and commits
three research artifacts.

No model loading, instruction authorization, or training.
"""

from pathlib import Path
from collections import Counter
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "a94ce4a"

SCRIPT = "experiments/day32/01_close_instruction_acquisition_audit.py"
EVIDENCE = "outputs/day32/01_instruction_acquisition_audit.json"
NOTE = "notes/day32_block1_instruction_acquisition_audit.md"

ARTIFACTS = {SCRIPT, EVIDENCE, NOTE}

SOURCE_MODULES = (
    "src/reasoning/libero_bound_source.py",
    "src/reasoning/bound_instruction_contract.py",
    "src/reasoning/runtime_instruction_provenance.py",
    "src/reasoning/bound_instruction_tensor_boundary.py",
    "src/reasoning/inference_source_boundary.py",
    "src/reasoning/temporal_provenance.py",
    "src/reasoning/adapter_authorization.py",
)

SEARCH_GROUPS = {
    "dataset_instruction_metadata": (
        "problem_info",
        "language_instruction",
        "local_hdf5_metadata",
    ),
    "runtime_instruction_claims": (
        "runtime_instruction_authenticated",
        "current_runtime_instruction",
        "external_attestation",
    ),
    "authentication_and_signature_terms": (
        "verify_signature",
        "ed25519",
        "public_key",
        "trusted_issuer",
    ),
    "replay_and_session_terms": (
        "nonce",
        "replay_window",
        "session_id",
        "issued_at",
        "expires_at",
    ),
    "external_acquisition_terms": (
        "rclpy",
        "rospy",
        "grpc",
        "websocket",
        "instruction_receiver",
        "command_channel",
    ),
}

EXTERNAL_MODULES = {
    "rclpy",
    "rospy",
    "grpc",
    "websockets",
    "websocket",
    "zmq",
    "paho",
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
    # Preserve leading spaces in Git porcelain entries.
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


def run_git(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
    )


def load_json(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def hash_file(relative):
    digest = sha256()
    with (ROOT / relative).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(relative, text):
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation: never overwrite existing evidence.
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text.rstrip("\n") + "\n")


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 32 BLOCK 1 — ACQUISITION AUDIT CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 31 closing commit",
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
    "Unexpected working-tree changes: " + repr(sorted(status())),
)
require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)
require(
    git("config", "user.email") == "yahyarimi01@gmail.com",
    "Unexpected Git author identity",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

print("PASS: Day 31 closing commit verified")
print("PASS: repository synchronized")
print("PASS: expected Git author identity")
print("PASS: only Block 1 script is untracked")


section("1. VERIFY DAY 31 FINAL RESEARCH EVIDENCE")

previous = load_json(
    "outputs/day31/04_final_gate_review.json"
)

require(
    previous["status"] == "DAY31_EVIDENCE_REVIEW_PASSED",
    "Day 31 research not closed",
)
require(
    previous["completed_blocks"] == [1, 2, 3, 4],
    "Day 31 blocks incomplete",
)
require(
    previous["total_negative_tests_passed"] == 81,
    "Day 31 negative-test evidence inconsistent",
)
require(
    previous["diagnostic_provenance_contract_implemented"]
    is True,
    "Prior provenance contract not verified",
)
require(
    previous["training_readiness"] is False,
    "Training prematurely authorized",
)
require(
    previous["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        f"{gate} prematurely promoted",
    )

for field in (
    "original_dataset_authenticated",
    "external_instruction_origin_authenticated",
    "runtime_instruction_authenticated",
    "non_oracle_reasoning_generator_verified",
    "global_adapter_enforcement_verified",
    "adapter_conditioning_authorized",
):
    require(
        previous[field] is False,
        "Unsupported previous gate result: " + field,
    )

print("PASS: Day 31 final gate evidence verified")
print("PASS: previous 81 negative tests recorded")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: adapter conditioning remains denied")


section("2. VERIFY PRIOR SOURCE INTEGRITY")

for relative in SOURCE_MODULES:
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing or symlinked source: " + relative,
    )

    ast.parse(path.read_text(encoding="utf-8"))

    print("PASS:", relative)

for relative in (
    "src/reasoning/runtime_instruction_provenance.py",
    "src/reasoning/adapter_authorization.py",
):
    require(
        relative in previous["implementation_sha256"],
        "Missing prior implementation fingerprint",
    )
    require(
        hash_file(relative) ==
        previous["implementation_sha256"][relative],
        "Prior implementation changed: " + relative,
    )

print("PASS: prior provenance contract fingerprint verified")
print("PASS: prior adapter boundary fingerprint verified")


section("3. VERIFY EXISTING DENIAL FUNCTIONS")

provenance_tree = ast.parse(
    (
        ROOT / "src/reasoning/runtime_instruction_provenance.py"
    ).read_text(encoding="utf-8")
)

adapter_tree = ast.parse(
    (
        ROOT / "src/reasoning/adapter_authorization.py"
    ).read_text(encoding="utf-8")
)


def require_raise(tree, function_name):
    functions = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
    ]

    require(
        len(functions) == 1,
        "Expected one function: " + function_name,
    )

    require(
        any(
            isinstance(node, ast.Raise)
            for node in ast.walk(functions[0])
        ),
        "Explicit rejection missing: " + function_name,
    )


require_raise(
    provenance_tree,
    "require_authenticated_runtime_instruction",
)

require_raise(
    adapter_tree,
    "require_authorized_injection",
)

print("PASS: runtime instruction denial structure retained")
print("PASS: adapter authorization denial structure retained")
print(
    "NOTE: these AST checks do not establish "
    "process-wide enforcement"
)


section("4. REPRODUCE TRACKED-SOURCE ACQUISITION INVENTORY")

tracked = subprocess.check_output(
    ["git", "ls-files", "-z", "--", "src", "experiments"],
    cwd=ROOT,
).split(b"\0")

python_files = sorted(
    ROOT / item.decode("utf-8")
    for item in tracked
    if item.endswith(b".py")
)

source_counts = Counter()
experiment_counts = Counter()
external_imports = []
parse_failures = []
files_inspected = 0
examples = []

for path in python_files:
    relative = str(path.relative_to(ROOT))

    require(
        path.is_file() and not path.is_symlink(),
        "Invalid tracked source: " + relative,
    )

    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (UnicodeError, SyntaxError) as error:
        parse_failures.append({
            "file": relative,
            "error": str(error),
        })
        continue

    files_inspected += 1
    counter = (
        source_counts
        if relative.startswith("src/")
        else experiment_counts
    )

    for number, line in enumerate(source.splitlines(), 1):
        for category, terms in SEARCH_GROUPS.items():
            if any(term in line for term in terms):
                counter[category] += 1

                if len(examples) < 24:
                    examples.append({
                        "file": relative,
                        "line": number,
                        "category": category,
                    })

    for node in ast.walk(tree):
        imported = []

        if isinstance(node, ast.Import):
            imported = [
                item.name for item in node.names
            ]
        elif isinstance(node, ast.ImportFrom):
            imported = [node.module or ""]

        for name in imported:
            if name.split(".")[0] in EXTERNAL_MODULES:
                external_imports.append({
                    "file": relative,
                    "line": node.lineno,
                    "module": name,
                })

require(
    not parse_failures,
    "Python source parsing failures detected",
)
require(
    files_inspected >= 230,
    "Tracked source inventory unexpectedly narrow",
)

print("PASS: tracked Python files inspected:", files_inspected)
print("PASS: source parsing failures: ZERO")

for category in SEARCH_GROUPS:
    print(
        category,
        "| src:", source_counts[category],
        "| experiments:", experiment_counts[category],
    )

print(
    "External acquisition-related imports:",
    len(external_imports),
)

for item in external_imports[:10]:
    print(
        "  ",
        item["file"],
        item["line"],
        item["module"],
    )


section("5. CLASSIFY AVAILABLE TRUST EVIDENCE")

classifications = [
    {
        "source": "local_hdf5_instruction_metadata",
        "status": "LOCAL_CONSISTENCY_ONLY",
        "independently_authenticated": False,
    },
    {
        "source": "offline_reference_annotation",
        "status": "REFERENCE_ONLY",
        "independently_authenticated": False,
    },
    {
        "source": "caller_supplied_instruction",
        "status": "UNTRUSTED",
        "independently_authenticated": False,
    },
    {
        "source": "external_issuer_identity",
        "status": "UNVERIFIED",
        "independently_authenticated": False,
    },
    {
        "source": "runtime_session_binding",
        "status": "UNVERIFIED",
        "independently_authenticated": False,
    },
    {
        "source": "trusted_freshness_and_replay_protection",
        "status": "UNVERIFIED",
        "independently_authenticated": False,
    },
    {
        "source": "adapter_conditioning",
        "status": "DENIED",
        "independently_authenticated": False,
    },
]

for item in classifications:
    print(
        item["source"],
        "=>",
        item["status"],
    )

print("PASS: no source promoted to trusted runtime status")


section("6. DEFINE BLOCK 2 RESEARCH REQUIREMENTS")

requirements = [
    "Explicitly classify external issuer and instruction source claims",
    "Reject caller-provided verification keys as trust anchors",
    "Bind instruction identity to exact payload and episode/session",
    "Reject stale, replayed, substituted and cross-session claims",
    "Avoid treating self-computed digests as cryptographic attestations",
    "Keep local HDF5 metadata and offline annotations diagnostic-only",
    "Do not create simulated authentication success evidence",
    "Keep adapter authorization separate and deny-by-default",
    "Require an independently operated acquisition source for future trust",
    "Retain G5/G6/G7 and training restrictions",
]

for number, requirement in enumerate(requirements, 1):
    print(f"{number}. {requirement}")


section("7. SAVE STRUCTURED BLOCK 1 EVIDENCE")

recorded_at = datetime.now().astimezone().isoformat()

report = {
    "research_day": 32,
    "block": 1,
    "execution_recorded_at": recorded_at,
    "baseline_commit": BASELINE,
    "status": "INSTRUCTION_ACQUISITION_EVIDENCE_AUDIT_PASSED",
    "method": "tracked_source_AST_and_keyword_inventory",
    "tracked_python_files_inspected": files_inspected,
    "source_parse_failures": parse_failures,
    "source_indicator_counts": dict(source_counts),
    "experiment_indicator_counts": dict(experiment_counts),
    "external_acquisition_imports": external_imports,
    "source_examples": examples,
    "trust_classifications": classifications,
    "future_contract_requirements": requirements,
    "inventory_proves_absence_of_other_pathways": False,
    "local_hdf5_instruction_consistency_previously_verified": True,
    "independent_dataset_authenticated": False,
    "external_instruction_origin_authenticated": False,
    "runtime_instruction_authenticated": False,
    "trusted_session_binding_verified": False,
    "trusted_replay_protection_verified": False,
    "independent_trust_anchor_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_enforcement_verified": False,
    "full_smolvla_integration_verified": False,
    "adapter_conditioning_authorized": False,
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
    "source_sha256": {
        relative: hash_file(relative)
        for relative in SOURCE_MODULES
    },
}

write_new(
    EVIDENCE,
    json.dumps(report, indent=2),
)

print("PASS: structured Block 1 evidence saved")


section("8. CREATE BLOCK 1 RESEARCH NOTE")

note = f"""# Day 32 Block 1 — Instruction Acquisition Evidence Audit

**Execution recorded:** {recorded_at}

**Starting commit:** `{BASELINE}`

## Research Objective

Determine what the current VLA research implementation
actually establishes about instruction acquisition.

Distinguish locally consistent HDF5 task instructions
from independently authenticated runtime commands.

## Source Audit

- Tracked Python files inspected: **{files_inspected}**
- Python parsing failures: **0**
- Reviewed dataset metadata, local provenance contracts,
  temporal checks and adapter authorization.
- Recorded authentication, replay, session and external
  acquisition indicator counts.
- External acquisition-related imports matching the
  selected inventory: **{len(external_imports)}**

The selected search indicators provide discovery
information only. Their absence does not prove that
no instruction acquisition functionality exists
elsewhere in external dependencies or runtime code.

## Research Findings

Local LIBERO HDF5 instruction metadata supports
consistency checks with the recorded observation,
episode and timestep.

Offline annotation agreement is reference evidence,
not independent proof of task assignment at runtime.

No independently trusted external issuer, runtime
session binding or freshness guarantee was established
by the reviewed evidence.

Caller-supplied hashes, verification keys, timestamps
and attestations cannot independently establish trust.

## Day 32 Block 2 Requirements

1. Define supported acquisition-claim fields and sources.
2. Require independently managed verification authority.
3. Reject caller-selected trust anchors.
4. Bind the exact instruction and source identity.
5. Detect inconsistent episode, session and ordering claims.
6. Reject replay and freshness claims lacking trusted state.
7. Keep HDF5 metadata and offline reasoning diagnostic-only.
8. Preserve adapter authorization as a separate denial.
9. Do not simulate successful runtime authentication.
10. Preserve scientific gates and training restrictions.

## Scientific Limitations

This audit does not establish a functioning cryptographic
instruction verifier or independently trusted transport.

It also does not prove full runtime data-flow coverage,
global PyTorch hook enforcement, or complete
SmolVLA inference integration.

No task-performance or reasoning-action faithfulness
improvement was measured.

## Research Gate Decision

- Local HDF5 consistency: **VERIFIED IN PRIOR TESTED SCOPE**
- External instruction origin: **UNVERIFIED**
- Trusted runtime session binding: **UNVERIFIED**
- Trusted replay protection: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Evidence Integrity

- Evidence file: `{EVIDENCE}`
- Evidence SHA-256: `{hash_file(EVIDENCE)}`

## Next Research Activity

Day 32 Block 2: implement and test a fail-closed
instruction acquisition evidence contract with
explicit rejection of unsupported trust claims.
"""

write_new(NOTE, note)

print("PASS: Block 1 research note saved")


section("9. VALIDATE EXACT RESEARCH ARTIFACT SCOPE")

expected = {
    "?? " + relative
    for relative in ARTIFACTS
}

require(
    status() == expected,
    "Unexpected working-tree changes: " + repr(sorted(status())),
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

print("PASS: exactly three research artifacts verified")
print("PASS: no unrelated repository modifications")


section("10. STAGE AND VALIDATE")

run_git(
    "add",
    "--",
    *sorted(ARTIFACTS),
)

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
print("PASS: Git whitespace validation")


section("11. COMMIT BLOCK 1")

run_git(
    "commit",
    "-m",
    "Day 32 Block 1: audit instruction acquisition trust evidence",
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


section("DAY 32 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)
print("Tracked Python files inspected:", files_inspected)
print("Runtime instruction authenticity: UNVERIFIED")
print("External issuer authentication: UNVERIFIED")
print("Trusted replay protection: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 32 BLOCK 1 CLOSURE COMPLETE")
