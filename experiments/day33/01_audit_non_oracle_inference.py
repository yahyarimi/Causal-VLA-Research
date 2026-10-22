"""Day 33 Block 1 — Non-oracle reasoning and inference audit.

Read-only inspection of tracked project sources and prior
research evidence.

Does not load SmolVLA, generate reasoning, register hooks,
modify datasets, construct optimizers, or perform training.

The only new file is this audit script itself.
"""

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import ast
import importlib.metadata
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "907477c"

SCRIPT = (
    "experiments/day33/"
    "01_audit_non_oracle_inference.py"
)

PRIORITY_MODULES = (
    "src/reasoning/learned_state_adapter.py",
    "src/reasoning/inference_source_boundary.py",
    "src/reasoning/inference_adapter_guard.py",
    "src/reasoning/temporal_provenance.py",
    "src/reasoning/temporal_adapter_guard.py",
    "src/reasoning/adapter_authorization.py",
    "src/reasoning/runtime_instruction_provenance.py",
    "src/reasoning/instruction_acquisition_evidence.py",
    "src/reasoning/bound_instruction_contract.py",
    "src/reasoning/bound_instruction_tensor_boundary.py",
)

SOURCE_INDICATORS = {
    "reasoning_ids": (
        "reasoning_ids",
        "reasoning_tokens",
        "reasoning_token_ids",
    ),
    "reasoning_generation": (
        "reasoning_generator",
        "generate_reasoning",
        "reasoning_predictor",
        "predict_reasoning",
    ),
    "oracle_reference_indicators": (
        "gold_reasoning",
        "reasoning_labels",
        "oracle_reasoning",
        "ground_truth_reasoning",
    ),
    "expert_action_indicators": (
        "expert_action",
        "expert_actions",
        "demonstration_action",
        "reference_action",
    ),
    "future_information_indicators": (
        "future_observation",
        "future_action",
        "next_observation",
        "future_state",
    ),
    "policy_inference_indicators": (
        "SmolVLAPolicy",
        "select_action",
        "predict_action_chunk",
        "from_pretrained",
    ),
    "adapter_integration_indicators": (
        "inject_reasoning",
        "register_forward_hook",
        "ReasoningStateAdapter",
        "AdapterAuthorizationBoundary",
    ),
    "instruction_boundary_indicators": (
        "runtime_instruction_authenticated",
        "audit_untrusted_acquisition_claim",
        "require_authenticated_runtime_instruction",
    ),
}

INTERESTING_CALLS = {
    "from_pretrained",
    "select_action",
    "predict_action_chunk",
    "generate",
    "generate_reasoning",
    "predict_reasoning",
    "register_forward_hook",
    "inject_reasoning_at_state_projection",
    "guarded_inference_adapter_injection",
    "guarded_temporal_adapter_injection",
    "require_authorized_injection",
}

RESEARCH_REQUIREMENTS = (
    "Identify the actual inference-time observation interface",
    "Identify how policy task instructions enter the inference batch",
    "Separate reasoning prototypes from generated predictions",
    "Establish a non-oracle reasoning-generation source",
    "Prevent offline labels from entering inference reasoning",
    "Prevent future observations or expert actions from entering reasoning",
    "Define temporal availability of each reasoning input",
    "Verify reasoning tensor shape, vocabulary, dtype, and device",
    "Determine whether a real SmolVLA inference path is available",
    "Retain central adapter denial until authorization is justified",
    "Establish appropriate evaluation metrics and evidence",
    "Preserve G5/G6/G7 and zero-training restrictions",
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


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing prior evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def top_level_definitions(tree):
    return [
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


def call_name(expression):
    if isinstance(expression, ast.Name):
        return expression.id

    if isinstance(expression, ast.Attribute):
        parent = call_name(expression.value)
        if parent:
            return parent + "." + expression.attr
        return expression.attr

    return None


section("DAY 33 BLOCK 1 — NON-ORACLE INFERENCE AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 32 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository is not synchronized",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

require(
    git_status() == {"?? " + SCRIPT},
    "Unexpected working-tree changes: "
    + repr(sorted(git_status())),
)

print("PASS: Day 32 closing commit verified")
print("PASS: repository synchronized")
print("PASS: only Block 1 audit script is untracked")
print(
    "Audit executed:",
    datetime.now().astimezone().isoformat(),
)


section("1. VERIFY DAY 32 RESEARCH BASELINE")

day32 = load_json(
    "outputs/day32/04_final_gate_review.json"
)

day31 = load_json(
    "outputs/day31/04_final_gate_review.json"
)

require(
    day32["status"] == "DAY32_EVIDENCE_REVIEW_PASSED",
    "Day 32 research not fully closed",
)

require(
    day32["completed_blocks"] == [1, 2, 3, 4],
    "Day 32 block closure incomplete",
)

require(
    day32["total_negative_tests_passed"] == 129,
    "Day 32 test evidence mismatch",
)

require(
    day31["status"] == "DAY31_EVIDENCE_REVIEW_PASSED",
    "Day 31 evidence incomplete",
)

for field in (
    "runtime_instruction_authenticated",
    "non_oracle_reasoning_generator_verified",
    "global_adapter_enforcement_verified",
    "full_smolvla_integration_verified",
    "adapter_conditioning_authorized",
    "training_readiness",
    "training_performed",
):
    require(
        day32[field] is False,
        "Unsupported previous claim: " + field,
    )

require(
    day32["optimizer_steps"] == 0,
    "Unexpected prior optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        day32["gates"][gate] == "UNVERIFIED",
        f"{gate} prematurely promoted",
    )

print("PASS: Day 32 final evidence verified")
print("PASS: 129 prior negative tests recorded")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: full SmolVLA integration UNVERIFIED")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("2. INVENTORY TRACKED PYTHON SOURCES")

tracked = subprocess.check_output(
    [
        "git",
        "ls-files",
        "-z",
        "--",
        "src",
        "experiments",
    ],
    cwd=ROOT,
).split(b"\0")

python_files = sorted(
    ROOT / entry.decode("utf-8")
    for entry in tracked
    if entry.endswith(b".py")
)

require(
    len(python_files) >= 230,
    "Unexpectedly small tracked-source inventory",
)

parsed_sources = {}
parsing_failures = []

for path in python_files:
    relative = str(path.relative_to(ROOT))

    require(
        path.is_file() and not path.is_symlink(),
        "Missing tracked source: " + relative,
    )

    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (UnicodeError, SyntaxError) as error:
        parsing_failures.append(
            (relative, str(error))
        )
        continue

    parsed_sources[relative] = (source, tree)

require(
    not parsing_failures,
    "Tracked Python parsing failures: "
    + repr(parsing_failures[:5]),
)

print("PASS: tracked Python files:", len(parsed_sources))
print("PASS: Python parsing failures: ZERO")

source_files = {
    relative: value
    for relative, value in parsed_sources.items()
    if relative.startswith("src/")
}

experiment_files = {
    relative: value
    for relative, value in parsed_sources.items()
    if relative.startswith("experiments/")
}

print("Tracked runtime/source modules:", len(source_files))
print("Tracked experiment modules:", len(experiment_files))


section("3. INSPECT EXISTING REASONING AND INFERENCE MODULES")

for relative in PRIORITY_MODULES:
    require(
        relative in parsed_sources,
        "Expected research module unavailable: " + relative,
    )

    source, tree = parsed_sources[relative]

    print("\nMODULE:", relative)

    definitions = top_level_definitions(tree)

    print("Top-level definitions:", definitions[:24])
    print("Source lines:", len(source.splitlines()))

    relevant = []

    for number, line in enumerate(
        source.splitlines(), 1
    ):
        if any(
            token in line
            for token in (
                "reasoning_ids",
                "reasoning_labels",
                "gold_reasoning",
                "register_forward_hook",
                "PermissionError",
                "adapter_conditioning_authorized",
                "runtime_instruction_authenticated",
            )
        ):
            relevant.append(
                (number, line.strip())
            )

    print("Relevant source references:", len(relevant))

    for number, line in relevant[:7]:
        print(f"  L{number}: {line[:120]}")

    if len(relevant) > 7:
        print(
            "  Additional matches:",
            len(relevant) - 7,
        )


section("4. INVENTORY REASONING AND ORACLE INDICATORS")

counts = {
    "src": Counter(),
    "experiments": Counter(),
}

samples = defaultdict(list)

for relative, (source, tree) in parsed_sources.items():
    scope = (
        "src"
        if relative.startswith("src/")
        else "experiments"
    )

    for number, line in enumerate(
        source.splitlines(), 1
    ):
        for category, tokens in SOURCE_INDICATORS.items():
            if any(token in line for token in tokens):
                counts[scope][category] += 1

                if len(samples[category]) < 12:
                    samples[category].append(
                        (relative, number, line.strip()[:135])
                    )

for category in SOURCE_INDICATORS:
    print(
        category,
        "| src:",
        counts["src"][category],
        "| experiments:",
        counts["experiments"][category],
    )

for category in (
    "oracle_reference_indicators",
    "expert_action_indicators",
    "future_information_indicators",
    "reasoning_generation",
):
    print("\nCATEGORY:", category)

    matches = [
        item
        for item in samples[category]
        if item[0].startswith("src/")
    ]

    if not matches:
        print("  No sampled runtime-source matches")
    else:
        for relative, number, line in matches[:8]:
            print(f"  {relative}:{number}: {line}")

print()
print(
    "IMPORTANT: keyword matches are review indicators, "
    "not verified data flow or proof of oracle leakage."
)


section("5. IDENTIFY STATIC POLICY AND GENERATOR CALL SITES")

call_sites = defaultdict(list)

for relative, (source, tree) in source_files.items():
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        name = call_name(node.func)

        if not name:
            continue

        final_component = name.split(".")[-1]

        if final_component in INTERESTING_CALLS:
            call_sites[final_component].append(
                (relative, node.lineno, name)
            )

for call in sorted(INTERESTING_CALLS):
    locations = call_sites[call]

    print(
        "\nCALL:",
        call,
        "| occurrences:",
        len(locations),
    )

    for relative, line, expression in locations[:6]:
        print(
            f"  {relative}:{line}: {expression}"
        )

print()
print(
    "NOTE: static call-site discovery does not "
    "show whether calls execute in actual inference."
)


section("6. LOCATE CANDIDATE INFERENCE IMPLEMENTATIONS")

filename_indicators = (
    "infer",
    "policy",
    "smolvla",
    "reason",
    "action",
    "rollout",
    "evaluation",
)

candidates = [
    relative
    for relative in sorted(source_files)
    if any(
        term in Path(relative).name.lower()
        for term in filename_indicators
    )
]

print("Candidate runtime/source files:", len(candidates))

for relative in candidates[:45]:
    source, tree = source_files[relative]

    print("\n", relative)
    print(
        "  Definitions:",
        top_level_definitions(tree)[:12],
    )

if len(candidates) > 45:
    print(
        "Additional candidates:",
        len(candidates) - 45,
    )


section("7. AUDIT STATIC INFERENCE INPUT AVAILABILITY")

input_categories = {
    "allowed_candidate_inputs": [
        "current observation images",
        "current robot proprioceptive state",
        "task instruction if provenance requirements are met",
        "causally available past observations",
        "causally available previous policy outputs",
    ],
    "forbidden_or_unverified_inputs": [
        "future observations",
        "future robot states",
        "expert demonstration actions",
        "ground-truth reasoning annotations",
        "offline gold reasoning labels",
        "oracle success or evaluation feedback",
        "unauthenticated runtime instructions",
    ],
}

for category, descriptions in input_categories.items():
    print("\n", category.upper())

    for description in descriptions:
        print("  -", description)

print()
print(
    "These are research requirements. The audit "
    "does not certify any live reasoning-input pipeline."
)

print(
    "A valid input category still requires verification "
    "of its origin, availability, and inference-time use."
)


section("8. CHECK LOCAL LIBRARY METADATA WITHOUT LOADING MODELS")

for distribution in (
    "torch",
    "transformers",
    "lerobot",
):
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = "NOT FOUND IN DISTRIBUTION METADATA"

    print(f"{distribution}: {version}")

print()
print(
    "NOTE: installed package metadata does not prove "
    "checkpoint availability or functioning SmolVLA inference."
)


section("9. ESTABLISH NON-ORACLE GENERATOR REQUIREMENTS")

for number, requirement in enumerate(
    RESEARCH_REQUIREMENTS, 1
):
    print(f"{number}. {requirement}")

print()
print(
    "Any new reasoning-source contract must be "
    "deny-by-default until its actual input origin "
    "and causal availability are verified."
)

print(
    "The contract must not promote local HDF5 "
    "instruction metadata into trusted runtime input."
)

print(
    "The contract must not authorize adapter "
    "conditioning simply because tensor shapes match."
)


section("10. RESEARCH LIMITATIONS AND GATE DECISION")

print("Non-oracle reasoning generator: UNVERIFIED")
print("Trusted runtime instruction authenticity: UNVERIFIED")
print("Full SmolVLA inference integration: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Oracle-free runtime data flow: NOT YET VERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer created: NO")
print("Optimizer steps: ZERO")
print("Learned training: NOT PERFORMED")


section("11. VERIFY AUDIT DID NOT MODIFY THE REPOSITORY")

require(
    git_status() == {"?? " + SCRIPT},
    "Unexpected repository modifications: "
    + repr(sorted(git_status())),
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository synchronization changed",
)

print("PASS: only Day 33 audit script remains untracked")
print("PASS: no source code modifications")
print("PASS: no dataset modifications")
print("PASS: no checkpoint loading")
print("PASS: no forward-hook registration")
print("PASS: no optimizer or training")
print("Block 1: AUDITED; GIT CLOSURE PENDING")

section("DAY 33 BLOCK 1 NON-ORACLE INFERENCE AUDIT COMPLETE")
