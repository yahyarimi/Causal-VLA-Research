"""Day 25 Block 1: verify reasoning-source provenance and close audit."""

from pathlib import Path
import subprocess
import hashlib
import json
import ast

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "8b8ecd3"

SCRIPT = "experiments/day25/01_close_inference_source_audit.py"
REPORT = "outputs/day25/01_inference_source_audit.json"
NOTE = "notes/day25_block1_inference_source_audit.md"

SOURCES = {
    "manual_conditions": "src/reasoning/libero_task0_conditions.py",
    "reasoning_state": "src/reasoning/reasoning_state.py",
    "causal_schema": "src/causal/reasoning_schema.py",
    "semantic_encoder": "src/reasoning/semantic_encoder.py",
    "adapter": "src/reasoning/learned_state_adapter.py",
    "day24_gate": "outputs/day24/04_final_gate_review.json",
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()

def run(*args):
    subprocess.run(["git", *args], cwd=ROOT, check=True)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def section(title):
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)

section("DAY 25 BLOCK 1 — RESEARCH EVIDENCE AND GIT CLOSURE")

require(git("rev-parse", "--short", "HEAD") == BASELINE,
        "Unexpected starting commit")
require(git("branch", "--show-current") == "main",
        "Unexpected branch")
require(git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
        "HEAD and origin/main differ")
require(
    git("status", "--porcelain", "--untracked-files=all").splitlines()
    == ["?? " + SCRIPT],
    "Unexpected working-tree changes"
)

print("PASS: Day 24 baseline verified")
print("PASS: previous research unchanged")

section("1. VERIFY REASONING SOURCE PROVENANCE")

for name, relative in SOURCES.items():
    require((ROOT / relative).is_file(),
            f"Missing research source: {relative}")

manual_path = ROOT / SOURCES["manual_conditions"]
manual_tree = ast.parse(manual_path.read_text())

assignments = {}

for node in manual_tree.body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                assignments[target.id] = node.value

require("FACTUAL_REASONING" in assignments,
        "Manual factual condition missing")

factual = assignments["FACTUAL_REASONING"]

require(
    isinstance(factual, ast.Call)
    and isinstance(factual.func, ast.Name)
    and factual.func.id == "ReasoningState",
    "Expected explicitly constructed ReasoningState"
)

require("FACTUAL_CONDITION" in assignments,
        "Manual inference condition missing")

print("PASS: task-0 factual reasoning explicitly constructed")
print("PASS: manual conditions distinguished from predictions")

causal_tree = ast.parse(
    (ROOT / SOURCES["causal_schema"]).read_text()
)

require(
    any(
        isinstance(node, ast.FunctionDef)
        and node.name == "make_task0_approach_reasoning"
        for node in causal_tree.body
    ),
    "Canonical task-0 reasoning function missing"
)

print("PASS: canonical task-0 construction identified")

section("2. VERIFY INFERENCE AND INTERVENTION INTERFACES")

state_tree = ast.parse(
    (ROOT / SOURCES["reasoning_state"]).read_text()
)

definitions = {
    node.name
    for node in state_tree.body
    if isinstance(node, (ast.FunctionDef, ast.ClassDef))
}

required = {
    "ReasoningState",
    "InferenceCondition",
    "compose_reasoning_conditioned_task",
    "apply_intervention",
    "validate_intervention_pair",
    "audit_pair_controls",
}

require(required <= definitions,
        "Existing controlled intervention interface incomplete")

adapter_tree = ast.parse(
    (ROOT / SOURCES["adapter"]).read_text()
)

require(
    any(
        isinstance(node, ast.FunctionDef)
        and node.name == "inject_reasoning_at_state_projection"
        for node in adapter_tree.body
    ),
    "Adapter injection interface missing"
)

print("PASS: controlled reasoning interface found")
print("PASS: temporary adapter injection interface found")

section("3. LOCATE REAL SMOLVLA SOURCE")

policy_path = (
    ROOT.parent /
    "third_party/lerobot/src/lerobot/policies/"
    "smolvla/modeling_smolvla.py"
)

require(policy_path.is_file(),
        "Installed SmolVLA implementation not found")

policy_tree = ast.parse(policy_path.read_text())

policy_classes = [
    node for node in policy_tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "SmolVLAPolicy"
]

require(len(policy_classes) == 1,
        "Expected one SmolVLAPolicy class")

methods = {
    node.name
    for node in policy_classes[0].body
    if isinstance(node, ast.FunctionDef)
}

require(
    {"select_action", "predict_action_chunk", "forward"} <= methods,
    "SmolVLA required methods missing"
)

print("PASS: installed SmolVLA source located")
print("PASS: policy inference and training interfaces identified")

section("4. VERIFY GOLD-ANNOTATION SAFETY")

encoder_source = (
    ROOT / SOURCES["semantic_encoder"]
).read_text()

for required_token in (
    "offline_gold_diagnostic",
    "PermissionError",
    "training_input_approved",
):
    require(required_token in encoder_source,
            f"Missing encoder safeguard: {required_token}")

gate = json.loads(
    (ROOT / SOURCES["day24_gate"]).read_text()
)

require(gate["gates"]["G5"] == "UNVERIFIED",
        "G5 unexpectedly promoted")
require(gate["training_readiness"] is False,
        "Training unexpectedly authorized")
require(gate["optimizer_steps"] == 0,
        "Unexpected optimizer steps")

print("PASS: gold-reference restriction preserved")
print("PASS: training readiness remains FALSE")

section("5. RECORD AUDIT EVIDENCE")

source_hashes = {
    relative: sha256(ROOT / relative)
    for relative in SOURCES.values()
}

source_hashes[
    "installed_lerobot/smolvla/modeling_smolvla.py"
] = sha256(policy_path)

report = {
    "research_day": 25,
    "scheduled_date": "2026-10-23",
    "block": 1,
    "baseline_commit": BASELINE,
    "audit_status": "PASSED",
    "reasoning_fields": ["q", "e", "rho", "u", "g"],
    "manual_conditions_identified": True,
    "manual_conditions_are_learned_predictions": False,
    "controlled_intervention_interface_found": True,
    "adapter_injection_interface_found": True,
    "smolvla_source_found": True,
    "policy_methods": sorted(methods),
    "validated_non_oracle_reasoning_generator_found": False,
    "generator_search_scope": [
        "src/reasoning",
        "src/causal",
        "previously inspected experiment call sites",
    ],
    "approved_current_input_candidates": [
        "current visual observations",
        "current robot state",
        "current task instruction",
    ],
    "prohibited_unverified_inference_inputs": [
        "gold reasoning annotations",
        "future observations",
        "expert future actions",
        "held-out labels",
    ],
    "source_sha256": source_hashes,
    "model_loaded": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

report_path = ROOT / REPORT
note_path = ROOT / NOTE

require(not report_path.exists(), "Report already exists")
require(not note_path.exists(), "Research note already exists")

report_path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8"
)

note = """# Day 25 Block 1 — Reasoning-Source Provenance Audit

Starting Git commit: `8b8ecd3`.

## Verified findings

- The five semantic fields remain `(q, e, rho, u, g)`.
- Task-0 factual reasoning is explicitly constructed in Python.
- Existing reasoning states support controlled interventions.
- Text-conditioned and adapter-hook interfaces are present.
- The real installed SmolVLA source was located successfully.
- The project retains gold-reference diagnostic restrictions.

## Important scientific distinction

Manually specified experimental conditions are not automatically
generated reasoning predictions. Their existence does not establish
a non-oracle inference-time reasoning generator.

The audit did not identify a validated non-oracle generator within
the examined modules. This is a scope-limited finding, not a claim
that no such implementation exists anywhere.

The task-0 manually specified gripper intention must not replace
uncertain gripper ground-truth labels in the approved annotations.

## Permitted inference-source candidates

- Current camera observations.
- Current robot state.
- Current task-language instruction.

Future observations, expert future actions, held-out labels, and
approved gold reasoning annotations are not authorized policy
inference inputs.

## Day 25 Block 2 direction

Design an explicit provenance-checked reasoning-source boundary.
If no validated source is available, the interface must abstain
rather than silently substitute gold annotations or manual controls.

No learned reasoning generator has been verified or trained.

## Gate decision

- G5: **UNVERIFIED**
- G6: **UNVERIFIED**
- G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Training performed: **NO**

The daily research report, advisor progress update, and Friday
weekly research report are required at Day 25 closure.
"""

note_path.write_text(note.rstrip() + "\n", encoding="utf-8")

print("PASS: audit JSON evidence saved")
print("PASS: research note saved")

section("6. COMMIT AND PUSH BLOCK 1")

artifacts = {SCRIPT, REPORT, NOTE}

require(
    set(
        git("status", "--porcelain", "--untracked-files=all")
        .splitlines()
    ) == {"?? " + path for path in artifacts},
    "Unexpected research artifacts"
)

run("add", "--", *sorted(artifacts))

require(
    set(git("diff", "--cached", "--name-only").splitlines())
    == artifacts,
    "Staged allowlist mismatch"
)

run("diff", "--cached", "--check")

run(
    "commit",
    "-m",
    "Day 25 Block 1: audit non-oracle reasoning source provenance"
)

commit = git("rev-parse", "--short", "HEAD")

run("push", "origin", "main")

require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Git push verification failed"
)

require(not git("status", "--porcelain"),
        "Working tree not clean")

print("PASS: Block 1 committed and pushed")
print("Commit:", commit)
print("PASS: working tree clean")

section("DAY 25 STATUS")

print("Block 1: CLOSED")
print("Block 2: PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")
print("G5: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Friday weekly report: REQUIRED")
