"""Day 30 Block 1: historical adapter-hook inventory and closure.

Static source-code audit only.
No model execution, hooks, datasets, or training are modified.
"""

from pathlib import Path
from collections import Counter
from datetime import datetime
import ast
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "2bcb40d"

SCRIPT = "experiments/day30/01_close_adapter_hook_audit.py"
EVIDENCE = "outputs/day30/01_adapter_hook_audit.json"
NOTE = "notes/day30_block1_adapter_hook_audit.md"

ARTIFACTS = {SCRIPT, EVIDENCE, NOTE}

CORE_FILES = (
    "src/reasoning/learned_state_adapter.py",
    "src/reasoning/inference_adapter_guard.py",
    "src/reasoning/temporal_adapter_guard.py",
    "src/reasoning/inference_source_boundary.py",
    "src/reasoning/temporal_provenance.py",
    "experiments/day23/05_native_loss_adapter_gradient.py",
)

TARGET_CALLS = (
    "register_forward_hook",
    "register_forward_pre_hook",
    "register_full_backward_hook",
    "guarded_temporal_adapter_injection",
    "guarded_inference_adapter_injection",
    "inject_reasoning_at_state_projection",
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


def run_git(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
    )


def digest_file(path):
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


section("DAY 30 BLOCK 1 — ADAPTER-HOOK AUDIT CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 29 closing commit",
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
    "Unexpected staged modifications",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Day 29 baseline verified")
print("PASS: repository synchronized")
print("PASS: research artifact scope verified")


section("1. VERIFY DAY 29 RESEARCH GATES")

previous = json.loads(
    (
        ROOT /
        "outputs/day29/04_final_gate_review.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"] ==
    "DAY29_EVIDENCE_REVIEW_PASSED",
    "Day 29 final evidence incomplete",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        f"{gate} unexpectedly promoted",
    )

require(
    previous["training_readiness"] is False,
    "Training prematurely authorized",
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

print("PASS: Day 29 final research evidence")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")


section("2. VERIFY PRIMARY SOURCE MODULES")

core_hashes = {}

for relative in CORE_FILES:
    path = ROOT / relative

    require(
        path.is_file(),
        "Required source file missing: " + relative,
    )

    tree = ast.parse(
        path.read_text(encoding="utf-8")
    )

    core_hashes[relative] = digest_file(path)

    definitions = [
        node.name
        for node in tree.body
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        )
    ]

    print("PASS:", relative)
    print("  Definitions:", definitions[:12])

print("PASS: all primary source modules inspected")


section("3. INVENTORY HOOK AND GUARD CALL SITES")

calls = []
counts = Counter()
source_files = 0
parse_failures = []

for directory in (ROOT / "src", ROOT / "experiments"):
    if not directory.is_dir():
        continue

    for path in sorted(directory.rglob("*.py")):
        if path.is_symlink():
            continue

        relative = str(path.relative_to(ROOT))

        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (UnicodeError, SyntaxError) as error:
            parse_failures.append({
                "file": relative,
                "error": str(error),
            })
            print("SKIPPED:", relative, error)
            continue

        source_files += 1
        lines = source.splitlines()

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue

            try:
                called = ast.unparse(node.func)
            except (ValueError, TypeError):
                continue

            matched = [
                token
                for token in TARGET_CALLS
                if called == token
                or called.endswith("." + token)
            ]

            if not matched:
                continue

            token = matched[0]
            number = node.lineno

            entry = {
                "file": relative,
                "line": number,
                "call": called,
                "category": token,
                "source_line": (
                    lines[number - 1].strip()[:200]
                ),
            }

            calls.append(entry)
            counts[token] += 1

require(
    not parse_failures,
    "Static audit could not parse every inspected file",
)

print("PASS: Python source files inspected:", source_files)

for token in TARGET_CALLS:
    print(
        f"{token}:",
        counts[token],
    )

print("Total matching call sites:", len(calls))


section("4. VERIFY HISTORICAL HOOK FINDINGS")

direct = [
    item for item in calls
    if item["category"] ==
    "register_forward_hook"
]

temporal_guard = [
    item for item in calls
    if item["category"] ==
    "guarded_temporal_adapter_injection"
]

direct_injection = [
    item for item in calls
    if item["category"] ==
    "inject_reasoning_at_state_projection"
]

require(
    len(direct) == 1,
    "Direct hook registration inventory changed",
)

require(
    direct[0]["file"] ==
    "src/reasoning/learned_state_adapter.py",
    "Direct hook source differs from initial audit",
)

require(
    len(temporal_guard) == 4,
    "Temporal guard inventory differs from initial audit",
)

print("PASS: one direct forward-hook registration site")
print("PASS: four temporal guarded-injection call sites")

print(
    "Direct injection function call sites:",
    len(direct_injection),
)

for entry in calls:
    print(
        f"{entry['file']}:{entry['line']}"
        f" | {entry['category']}"
        f" | {entry['source_line']}"
    )


section("5. INSPECT DIRECT INJECTION ENTRY POINT")

adapter_path = (
    ROOT /
    "src/reasoning/learned_state_adapter.py"
)

adapter_source = adapter_path.read_text(encoding="utf-8")
adapter_tree = ast.parse(adapter_source)

functions = {
    node.name: node
    for node in adapter_tree.body
    if isinstance(node, ast.FunctionDef)
}

require(
    "inject_reasoning_at_state_projection" in functions,
    "Direct injection function missing",
)

function = functions[
    "inject_reasoning_at_state_projection"
]

function_calls = []

for node in ast.walk(function):
    if isinstance(node, ast.Call):
        try:
            function_calls.append(
                ast.unparse(node.func)
            )
        except (ValueError, TypeError):
            pass

require(
    any(
        call.endswith(".register_forward_hook")
        for call in function_calls
    ),
    "Expected forward-hook registration missing",
)

has_finally = any(
    isinstance(node, ast.Try)
    and bool(node.finalbody)
    for node in ast.walk(function)
)

has_handle_remove = any(
    call.endswith(".remove")
    for call in function_calls
)

require(
    has_finally and has_handle_remove,
    "Expected hook-cleanup structure missing",
)

function_source = ast.get_source_segment(
    adapter_source,
    function,
)

require(
    isinstance(function_source, str)
    and function_source.strip(),
    "Cannot extract injection function source",
)

direct_function_has_permission_raise = any(
    isinstance(node, ast.Raise)
    and node.exc is not None
    and (
        (
            isinstance(node.exc, ast.Call)
            and isinstance(node.exc.func, ast.Name)
            and node.exc.func.id == "PermissionError"
        )
        or (
            isinstance(node.exc, ast.Name)
            and node.exc.id == "PermissionError"
        )
    )
    for node in ast.walk(function)
)

print("PASS: direct injection function identified")
print("PASS: direct forward-hook registration identified")
print("PASS: cleanup structure detected")
print(
    "Direct-function PermissionError raise detected:",
    direct_function_has_permission_raise,
)

print(
    "NOTE: static inspection does not establish "
    "whether this entry point can be exploited"
)

print(
    "NOTE: the audit does not prove that every "
    "runtime hook pathway has been enumerated"
)


section("6. IDENTIFY REMAINING SECURITY QUESTIONS")

requirements = [
    "Verify whether direct injection can be invoked without guard authorization",
    "Inspect imports and aliases of the direct injection function",
    "Define one centralized adapter authorization boundary",
    "Preserve fail-closed behavior for untrusted reasoning IDs",
    "Reject unauthenticated runtime task instructions",
    "Verify hook removal during exceptions and rejected requests",
    "Check that rejected requests cannot mutate model parameters",
    "Check that diagnostic-only inputs never authorize inference",
    "Avoid claiming global enforcement before integration tests",
    "Keep G5/G6/G7 unverified until independent gate evidence exists",
]

for number, requirement in enumerate(
    requirements,
    start=1,
):
    print(f"{number}. {requirement}")


section("7. SAVE BLOCK 1 RESEARCH EVIDENCE")

require(
    not (ROOT / EVIDENCE).exists(),
    "Block 1 evidence already exists",
)

execution_recorded_at = (
    datetime.now().astimezone().isoformat()
)

report = {
    "research_day": 30,
    "block": 1,
    "execution_recorded_at": execution_recorded_at,
    "baseline_commit": BASELINE,
    "status": "ADAPTER_HOOK_STATIC_AUDIT_PASSED",
    "audit_method": "Python AST static source inspection",
    "source_files_inspected": source_files,
    "parse_failures": parse_failures,
    "call_site_counts": dict(counts),
    "matching_call_sites": calls,
    "direct_forward_hook_registrations": len(direct),
    "temporal_guard_call_sites": len(temporal_guard),
    "direct_injection_function_call_sites": len(
        direct_injection
    ),
    "direct_injection_entry_point":
        "inject_reasoning_at_state_projection",
    "direct_injection_source":
        "src/reasoning/learned_state_adapter.py",
    "hook_cleanup_finally_detected": has_finally,
    "hook_remove_call_detected": has_handle_remove,
    "direct_function_permission_raise_detected":
        direct_function_has_permission_raise,
    "potential_guard_bypass_requires_testing": True,
    "actual_guard_bypass_demonstrated": False,
    "global_hook_inventory_proven_complete": False,
    "global_adapter_enforcement_verified": False,
    "runtime_instruction_authenticated": False,
    "original_dataset_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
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
    "core_source_sha256": core_hashes,
    "next_requirements": requirements,
}

(ROOT / EVIDENCE).write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: static audit evidence saved")


section("8. WRITE BLOCK 1 RESEARCH NOTE")

note = f"""# Day 30 Block 1 — Historical Adapter-Hook Audit

**Execution recorded:** {execution_recorded_at}

**Starting Git commit:** `{BASELINE}`

## Research Objective

Identify historical reasoning-adapter injection mechanisms
and determine which pathways require authorization review
before reasoning-conditioned inference can be enabled.

## Audit Method

Performed read-only Python AST inspection of the local
`src/` and `experiments/` directories.

The expanded scan includes direct invocations of
`inject_reasoning_at_state_projection`, which were not
counted in the initial Day 30 audit.

## Verified Findings

- Python source files inspected: **{source_files}**
- Direct forward-hook registrations: **{len(direct)}**
- Temporal guarded-injection call sites: **{len(temporal_guard)}**
- Direct injection function call sites: **{len(direct_injection)}**
- Hook cleanup in `finally`: **Detected**
- Hook-handle removal call: **Detected**

The direct injection entry point is:

`src/reasoning/learned_state_adapter.py`

`inject_reasoning_at_state_projection(...)`

It calls `register_forward_hook(...)` and contains a
`finally`-based hook removal structure.

## Security Interpretation

The direct injection function represents an entry point
that needs explicit authorization review.

The static audit does not establish that unauthorized
conditioning succeeded, nor that it is impossible.

Static AST inspection cannot guarantee detection of
dynamic imports, aliases, monkey-patching, reflection,
third-party hooks or other runtime pathways.

A `finally` cleanup structure is useful but requires
runtime verification, including exception-path tests.

## Block 2 Requirements

1. Design centralized adapter authorization checks.
2. Determine whether historical direct injection bypasses
   current guard requirements.
3. Reject unauthenticated task text and reasoning IDs.
4. Test cleanup and parameter preservation.
5. Keep any proposed replacement boundary fail-closed.
6. Avoid asserting global enforcement before testing
   all relevant integration paths.

## Research Gate Status

- Direct hook location: **IDENTIFIED**
- Historical hook cleanup structure: **IDENTIFIED**
- Actual unauthorized bypass: **NOT DEMONSTRATED**
- Global adapter protection: **UNVERIFIED**
- Runtime task-instruction provenance: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Evidence

- `{EVIDENCE}`
- Evidence SHA-256: `{digest_file(ROOT / EVIDENCE)}`
"""

require(
    not (ROOT / NOTE).exists(),
    "Block 1 note already exists",
)

(ROOT / NOTE).write_text(
    note.rstrip("\n") + "\n",
    encoding="utf-8",
)

print("PASS: Block 1 research note saved")


section("9. VALIDATE RESEARCH ARTIFACT SCOPE")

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
    "Unexpected research artifact scope",
)

for relative in ARTIFACTS:
    path = ROOT / relative
    require(
        path.is_file() and path.stat().st_size > 0,
        "Missing or empty artifact: " + relative,
    )

print("PASS: exactly three research artifacts verified")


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
    "Staged artifact mismatch",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly three artifacts staged")
print("PASS: Git whitespace validation")


section("11. COMMIT BLOCK 1")

run_git(
    "commit",
    "-m",
    "Day 30 Block 1: audit historical adapter hook paths",
)

commit = git(
    "rev-parse",
    "--short",
    "HEAD",
)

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
    not git("status", "--porcelain"),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 30 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("Commit:", commit)
print("Direct hook entry point: IDENTIFIED")
print("Actual authorization bypass: NOT DEMONSTRATED")
print("Global adapter protection: UNVERIFIED")
print("Runtime instruction provenance: UNVERIFIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 30 BLOCK 1 CLOSURE COMPLETE")
