"""Day 39 Block 4K — static dynamic-evaluation input-trust audit.

Inspect two previously identified LIBERO eval() call sites and
their source-level input dependencies.

Run synthetic numeric-token rejection tests using independent,
strict lexical validation. This does NOT execute or validate
LIBERO's eval implementation.

No imports or execution of LIBERO, MuJoCo or robosuite.
No original demonstration HDF5 access.
No policy inference, simulator actions, optimizer or training.
"""

from collections import Counter
from datetime import datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
import ast
import json
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "ebacda3"

SCRIPT = "experiments/day39/04k_audit_dynamic_evaluation_trust.py"
OUTPUT = "outputs/day39/04k_dynamic_evaluation_trust.json"

PRIOR_J = "outputs/day39/04j_reconstruction_dependencies.json"
PRIOR_G = "outputs/day39/04g_tabletop_source_path.json"
PRIOR_E = "outputs/day39/04e_region_geometry_provenance.json"
PRIOR_B = "outputs/day39/04b_bddl_xml_structure.json"

EXPECTED_EVALUATIONS = {
    "envs/bddl_utils.py": {
        "line": 36,
        "function": "get_regions",
    },
    "envs/regions/__init__.py": {
        "line": 36,
        "function": "update_region_samplers",
    },
}

BDDL_SHA256 = (
    "9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b"
)

NUMBER_PATTERN = re.compile(
    r"[+-]?(?:"
    r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
    r")\Z"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*arguments):
    return subprocess.check_output(
        ["git", *arguments],
        cwd=ROOT,
        text=True,
    ).strip()


def status():
    return set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    )


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


def digest(raw):
    return sha256(raw).hexdigest()


def numeric_token_accepted(token):
    """Independent safe lexical test; NEVER evaluates expressions."""
    if not isinstance(token, str):
        return False

    if NUMBER_PATTERN.fullmatch(token) is None:
        return False

    try:
        value = float(token)
    except (ValueError, OverflowError):
        return False

    return isfinite(value)


def containing_function(tree, line_number):
    candidates = [
        node
        for node in ast.walk(tree)
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        )
        and node.lineno <= line_number
        <= getattr(node, "end_lineno", node.lineno)
    ]

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda node: (
            node.end_lineno - node.lineno,
            -node.lineno,
        ),
    )


def inspect_evaluation(relative, source_root, expected, reference_hash):
    path = source_root / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(source_root),
        "Invalid source path: " + relative,
    )

    raw = path.read_bytes()

    require(
        len(raw) <= 1_000_000,
        "Unexpected oversized source file",
    )
    require(
        digest(raw) == reference_hash,
        "Source fingerprint mismatch: " + relative,
    )

    source = raw.decode("utf-8")
    lines = source.splitlines()
    tree = ast.parse(source, filename=relative)

    eval_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "eval"
    ]

    require(
        len(eval_calls) == 1,
        "Expected exactly one eval() call: " + relative,
    )

    call = eval_calls[0]

    require(
        call.lineno == expected["line"],
        "Evaluation call line changed: " + relative,
    )
    require(
        len(call.args) >= 1,
        "Missing eval() input expression",
    )

    owner = containing_function(tree, call.lineno)

    require(
        owner is not None
        and owner.name == expected["function"],
        "Unexpected evaluation-containing function",
    )

    arguments = [
        argument.arg
        for argument in owner.args.posonlyargs
        + owner.args.args
        + owner.args.kwonlyargs
    ]

    expression = ast.unparse(call.args[0])

    identifiers = sorted({
        node.id
        for node in ast.walk(call.args[0])
        if isinstance(node, ast.Name)
    })

    excerpt_start = max(1, call.lineno - 8)
    excerpt_end = min(len(lines), call.lineno + 4)

    excerpt = [
        {
            "line": number,
            "source": lines[number - 1],
        }
        for number in range(
            excerpt_start,
            excerpt_end + 1,
        )
    ]

    surrounding_assignments = []

    for node in ast.walk(owner):
        if not isinstance(
            node,
            (ast.Assign, ast.AugAssign, ast.For),
        ):
            continue

        if node.lineno > call.lineno:
            continue

        if node.lineno < owner.lineno:
            continue

        expression_text = ast.unparse(node)

        if len(surrounding_assignments) >= 40:
            break

        surrounding_assignments.append({
            "line": node.lineno,
            "statement": expression_text[:400],
        })

    return {
        "source_file": relative,
        "source_sha256": digest(raw),
        "eval_line": call.lineno,
        "containing_function": owner.name,
        "containing_function_arguments": arguments,
        "eval_first_argument_expression": expression,
        "eval_argument_identifiers": identifiers,
        "source_excerpt": excerpt,
        "preceding_assignment_loop_inventory":
            sorted(
                surrounding_assignments,
                key=lambda item: item["line"],
            ),
        "static_input_provenance_assessment":
            "PARTIAL_SYNTACTIC_EVIDENCE_ONLY",
        "input_fully_trusted": False,
        "input_sanitization_verified": False,
        "exploitability_verified": False,
        "evaluation_executed": False,
    }


section("DAY 39 BLOCK 4K — INPUT-TRUST PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 4J closing commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "Git synchronization mismatch",
)
require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)
require(
    not git("diff", "--name-only"),
    "Unexpected tracked modifications",
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected research-artifact scope: "
    + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4K evidence",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Run inside smolvla_local",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

j = json.loads(
    (ROOT / PRIOR_J).read_text(encoding="utf-8")
)
g = json.loads(
    (ROOT / PRIOR_G).read_text(encoding="utf-8")
)
e = json.loads(
    (ROOT / PRIOR_E).read_text(encoding="utf-8")
)
b = json.loads(
    (ROOT / PRIOR_B).read_text(encoding="utf-8")
)

require(
    j["status"]
    == "STATIC_RECONSTRUCTION_DEPENDENCY_AUDIT_COMPLETED",
    "Block 4J evidence incomplete",
)
require(
    j["baseline_commit"] == "ec09f5c",
    "Block 4J provenance baseline mismatch",
)
require(
    j["committed_block_count"] == 9,
    "Prior evidence manifest incomplete",
)
require(
    g["status"]
    == "STATIC_TABLETOP_SOURCE_PATH_AUDIT_COMPLETED",
    "Block 4G evidence incomplete",
)
require(
    e["status"]
    == "STATIC_REGION_GEOMETRY_PROVENANCE_AUDIT_COMPLETED",
    "Block 4E evidence incomplete",
)
require(
    j["dynamic_evaluation_references"] == 2
    and g["dynamic_evaluation_reference_count"] == 2,
    "Prior dynamic-evaluation inventory changed",
)

for record in (j, g, e):
    require(
        record["optimizer_steps"] == 0
        and record["training_readiness"] is False
        and record["live_rollout_authorized"] is False
        and record["adapter_conditioning_authorized"] is False,
        "Scientific restriction changed",
    )
    require(
        all(
            record["gates"][gate] == "UNVERIFIED"
            for gate in ("G5", "G6", "G7")
        ),
        "Research gate improperly promoted",
    )

source_root = Path(j["source_root"]).resolve()

require(
    source_root.is_dir()
    and source_root.name == "libero"
    and source_root == Path(g["libero_source_root"]).resolve(),
    "LIBERO source root changed",
)

print("PASS: baseline ebacda3 verified")
print("PASS: Blocks 4E, 4G and 4J evidence verified")
print("PASS: exact new research-artifact scope")
print("PASS: scientific restrictions preserved")


section("1. RECHECK HISTORICAL DEPENDENCY STATUS")

nodes = {
    item["id"]: item
    for item in j["dependency_graph"]
}

require(
    len(nodes) == 21,
    "Unexpected reconstruction dependency inventory",
)

require(
    nodes["dynamic_evaluation_safety"]["status"] == "OPEN",
    "Dynamic-evaluation safety already promoted",
)
require(
    nodes["live_libero_rollout"]["status"]
    == "NOT_AUTHORIZED",
    "LIBERO rollout incorrectly authorized",
)

counts = Counter(
    item["status"]
    for item in nodes.values()
)

require(
    counts == {
        "STATIC_SUPPORTED": 8,
        "OPEN": 10,
        "NOT_AUTHORIZED": 3,
    },
    "Unexpected historical dependency statuses",
)

print("PASS: dependency graph contains 21 nodes")
print("PASS: dynamic_evaluation_safety remains OPEN")
print("PASS: rollout remains NOT_AUTHORIZED")


section("2. INSPECT TWO PINNED EVALUATION SITES")

previous = g["dynamic_evaluation_references"]
results = {}

for relative, expected in EXPECTED_EVALUATIONS.items():
    historical = previous.get(relative, [])

    require(
        len(historical) == 1
        and historical[0]["function"] == "eval"
        and historical[0]["line"] == expected["line"],
        "Previous evaluation reference changed",
    )

    result = inspect_evaluation(
        relative,
        source_root,
        expected,
        j["source_sha256"][relative],
    )

    results[relative] = result

    print()
    print("SOURCE:", relative)
    print("SHA256:", result["source_sha256"])
    print(
        "FUNCTION:",
        result["containing_function"],
    )
    print("LINE:", result["eval_line"])
    print(
        "FUNCTION ARGUMENTS:",
        result["containing_function_arguments"],
    )
    print(
        "EVAL INPUT EXPRESSION:",
        result["eval_first_argument_expression"],
    )
    print(
        "INPUT IDENTIFIERS:",
        result["eval_argument_identifiers"],
    )

    for excerpt in result["source_excerpt"]:
        print(
            "  L" + str(excerpt["line"]),
            excerpt["source"].strip(),
        )

    print("Input trust: UNVERIFIED")
    print("Evaluation: NOT EXECUTED")

require(
    len(results) == 2,
    "Expected two pinned evaluation sites",
)

print()
print("PASS: 2/2 evaluation sites inspected statically")
print("PASS: source fingerprints unchanged")
print("PASS: no eval/exec/compile performed")


section("3. RUN INDEPENDENT SYNTHETIC LEXICAL TESTS")

synthetic_cases = {
    "zero": ("0", True),
    "negative_decimal": ("-1.25", True),
    "signed_exponent": ("+2e-3", True),
    "positive_decimal": ("3.14159", True),
    "expression": ("1+2", False),
    "function_call": ("float(1)", False),
    "attribute_access": ("np.pi", False),
    "nonfinite_nan": ("nan", False),
    "nonfinite_inf": ("inf", False),
    "list_literal": ("[1,2]", False),
    "import_expression": (
        "__import__('os').system('echo X')",
        False,
    ),
}

synthetic_results = {}

for name, (token, expected) in synthetic_cases.items():
    actual = numeric_token_accepted(token)

    require(
        actual is expected,
        "Synthetic lexical test failed: " + name,
    )

    synthetic_results[name] = {
        "token": token,
        "accepted": actual,
        "expected": expected,
        "passed": True,
        "libero_eval_executed": False,
    }

    print(
        "PASS:",
        name,
        "|",
        "ACCEPT" if actual else "REJECT",
    )

print(
    "PASS:",
    len(synthetic_results),
    "independent lexical controls",
)
print("LIMITATION: this does NOT validate LIBERO's parser")


section("4. VERIFY RECORDED BDDL YAW EVIDENCE")

bddl_path = Path(b["bddl_path"])

require(
    bddl_path.is_file()
    and digest(bddl_path.read_bytes()) == BDDL_SHA256,
    "BDDL candidate fingerprint changed",
)

regions = e["region_geometry_results"]

yaw_entries = {
    name: result["bddl"]["yaw_numeric_pairs"]
    for name, result in regions.items()
    if result["bddl"]["yaw_rotation_declared"]
}

require(
    set(yaw_entries) == {"cabinet_region"},
    "Unexpected BDDL yaw-region inventory",
)

require(
    len(yaw_entries["cabinet_region"]) == 1,
    "Expected one cabinet yaw interval",
)

yaw_pair = yaw_entries["cabinet_region"][0]

require(
    len(yaw_pair) == 2
    and all(
        isinstance(value, (int, float))
        and isfinite(value)
        for value in yaw_pair
    ),
    "Unexpected recorded yaw evidence",
)

print("PASS: local BDDL candidate hash unchanged")
print("Yaw declaration region: cabinet_region")
print("Recorded numeric interval:", yaw_pair)
print("PASS: two finite numeric values recorded")
print("LIMITATION: historical BDDL identity UNVERIFIED")
print("LIMITATION: complete BDDL input trust UNVERIFIED")


section("5. IDENTIFY DEPENDENT RECONSTRUCTION GATES")

dependent_ids = set()
frontier = {"dynamic_evaluation_safety"}

while frontier:
    current = frontier.pop()

    for identifier, item in nodes.items():
        if current not in item["prerequisites"]:
            continue

        if identifier in dependent_ids:
            continue

        dependent_ids.add(identifier)
        frontier.add(identifier)

print(
    "Downstream dependency nodes:",
    len(dependent_ids),
)

for identifier in sorted(dependent_ids):
    print(
        nodes[identifier]["status"],
        "|",
        identifier,
    )

require(
    "runtime_region_semantics" in dependent_ids,
    "Expected region semantics dependency missing",
)
require(
    "live_libero_rollout" in dependent_ids,
    "Expected rollout dependency missing",
)
require(
    "training" in dependent_ids,
    "Expected training dependency missing",
)

print("PASS: downstream dependencies remain unchanged")
print("PASS: no runtime gate promoted")


section("6. PRESERVE SECURITY AND SCIENTIFIC LIMITATIONS")

review_priorities = [
    {
        "item": "bddl_eval_input_validation",
        "purpose": (
            "Establish the complete origin and validation "
            "of yaw tokens before any runtime parser use"
        ),
        "status": "OPEN",
    },
    {
        "item": "sampler_registry_eval_boundary",
        "purpose": (
            "Determine how sampler class names enter the "
            "registry and whether they can be controlled"
        ),
        "status": "OPEN",
    },
    {
        "item": "safe_parser_design_review",
        "purpose": (
            "Assess whether a non-evaluating parser or "
            "explicit allowlist can replace dynamic evaluation"
        ),
        "status": "PROPOSED_NOT_IMPLEMENTED",
    },
    {
        "item": "controlled_runtime_security_validation",
        "purpose": (
            "Require separately authorized verification "
            "before enabling any simulator runtime"
        ),
        "status": "NOT_AUTHORIZED",
    },
]

print("Dynamic-evaluation input safety: UNVERIFIED")
print("Observed exploitability: NOT ASSESSED")
print("Synthetic token controls: NOT A LIBERO SECURITY PROOF")
print("Historical source identity: UNVERIFIED")
print("Historical task identity: UNVERIFIED")
print("Coordinate-frame equivalence: UNVERIFIED")
print("Runtime initialization parity: UNVERIFIED")
print("Controller compatibility: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Live causal faithfulness: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE STRUCTURED BLOCK 4K EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "static_dynamic_evaluation_input_trust_audit",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "STATIC_EVALUATION_TRUST_BOUNDARY_AUDIT_COMPLETED",
    "prior_block4j_verified": True,
    "source_root": str(source_root),
    "source_evaluation_sites": results,
    "evaluation_site_count": 2,
    "synthetic_numeric_token_results": synthetic_results,
    "synthetic_numeric_token_tests_passed":
        len(synthetic_results),
    "bddl_sha256": BDDL_SHA256,
    "recorded_bddl_yaw_regions": yaw_entries,
    "reconstruction_dependency_count": len(nodes),
    "dependent_reconstruction_nodes":
        sorted(dependent_ids),
    "review_priorities": review_priorities,
    "source_fingerprints_verified": True,
    "evaluation_sites_inspected_statically": True,
    "independent_lexical_controls_verified": True,
    "libero_parser_security_verified": False,
    "dynamic_evaluation_input_safety_verified": False,
    "dynamic_evaluation_exploitability_verified": False,
    "dynamic_evaluation_executed": False,
    "runtime_security_validation_authorized": False,
    "historical_libero_source_identity_verified": False,
    "historical_bddl_identity_verified": False,
    "coordinate_frame_equivalence_verified": False,
    "runtime_region_semantics_verified": False,
    "runtime_initialization_parity_verified": False,
    "controller_action_compatibility_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "live_causal_reasoning_action_faithfulness_verified": False,
    "original_hdf5_opened": False,
    "original_observation_values_read": False,
    "original_state_values_read": False,
    "original_init_state_values_read": False,
    "expert_action_values_read": False,
    "libero_runtime_modules_imported": False,
    "simulator_model_loaded": False,
    "simulator_environment_created": False,
    "simulator_actions_executed": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "packages_installed_or_modified": False,
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
    "libero_task_success_evaluated": False,
    "adapter_conditioning_authorized": False,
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

with (ROOT / OUTPUT).open(
    "x", encoding="utf-8"
) as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + SCRIPT,
        "?? " + OUTPUT,
    },
    "Unexpected research artifact scope after audit",
)
require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline unexpectedly changed",
)

print("PASS: Block 4K evidence saved")
print("PASS: exactly two untracked research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: no original demonstration HDF5 access")
print("PASS: no LIBERO/MuJoCo runtime execution")
print("PASS: no dynamic evaluation performed")
print("PASS: no policy inference or robot actions")
print("PASS: no optimizer or training")
print("PASS: evaluation input safety remains UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: LIBERO rollout NOT AUTHORIZED")
print("PASS: adapter conditioning DENIED")
print("PASS: commit and push deferred for review")

section("DAY 39 BLOCK 4K INPUT-TRUST AUDIT COMPLETE")
