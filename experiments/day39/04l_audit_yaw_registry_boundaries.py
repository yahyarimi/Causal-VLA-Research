"""Day 39 Block 4L — static yaw/registry input-boundary audit.

Read:
- committed research evidence
- local candidate BDDL text
- fingerprint-pinned local LIBERO Python source

Inspect AST and test independent synthetic lexical validators.

NEVER import or execute LIBERO, robosuite, MuJoCo, or eval().
NEVER open the original demonstration HDF5.
NEVER execute policy, robot actions, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from math import isclose, isfinite
from collections import Counter
import ast
import json
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "d710f7d"

SCRIPT = "experiments/day39/04l_audit_yaw_registry_boundaries.py"
OUTPUT = "outputs/day39/04l_yaw_registry_boundaries.json"

PRIOR_K = "outputs/day39/04k_dynamic_evaluation_trust.json"
PRIOR_J = "outputs/day39/04j_reconstruction_dependencies.json"
PRIOR_E = "outputs/day39/04e_region_geometry_provenance.json"
PRIOR_B = "outputs/day39/04b_bddl_xml_structure.json"

BDDL_SHA256 = (
    "9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b"
)

EVALUATION_SITES = {
    "envs/bddl_utils.py": ("get_regions", 36),
    "envs/regions/__init__.py": ("update_region_samplers", 36),
}

NUMBER = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?\Z"
)

IDENTIFIER = re.compile(
    r"[A-Za-z_][A-Za-z_0-9]*\Z"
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


def status():
    return set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    )


def section(name):
    print("\n" + "=" * 68, flush=True)
    print(name, flush=True)
    print("=" * 68, flush=True)


def digest(data):
    return sha256(data).hexdigest()


def numeric_token(token):
    """Independent lexical validator, not LIBERO's parser."""
    if not isinstance(token, str):
        return False
    if NUMBER.fullmatch(token) is None:
        return False
    try:
        return isfinite(float(token))
    except (ValueError, OverflowError):
        return False


def identifier_token(token):
    """Synthetic syntax check, NOT a secure class allowlist."""
    if not isinstance(token, str):
        return False
    if IDENTIFIER.fullmatch(token) is None:
        return False
    if "__" in token:
        return False
    return True


def find_function(tree, name):
    nodes = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    ]
    require(len(nodes) == 1, "Expected one function: " + name)
    return nodes[0]


def source_excerpt(lines, centre, before=7, after=5):
    return [
        {
            "line": index,
            "source": lines[index - 1],
        }
        for index in range(
            max(1, centre - before),
            min(len(lines), centre + after) + 1,
        )
    ]


section("DAY 39 BLOCK 4L — INPUT-BOUNDARY PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 4K closing commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "GitHub synchronization mismatch",
)
require(
    not git("diff", "--name-only")
    and not git("diff", "--cached", "--name-only"),
    "Unexpected tracked or staged changes",
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree scope: "
    + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4L evidence",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Expected smolvla_local environment",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

k = json.loads((ROOT / PRIOR_K).read_text(encoding="utf-8"))
j = json.loads((ROOT / PRIOR_J).read_text(encoding="utf-8"))
e = json.loads((ROOT / PRIOR_E).read_text(encoding="utf-8"))
b = json.loads((ROOT / PRIOR_B).read_text(encoding="utf-8"))

require(
    k["status"] == "STATIC_EVALUATION_TRUST_BOUNDARY_AUDIT_COMPLETED",
    "Block 4K evidence incomplete",
)
require(
    k["baseline_commit"] == "ebacda3",
    "Block 4K provenance baseline mismatch",
)
require(
    j["status"]
    == "STATIC_RECONSTRUCTION_DEPENDENCY_AUDIT_COMPLETED",
    "Block 4J evidence incomplete",
)
require(
    e["status"]
    == "STATIC_REGION_GEOMETRY_PROVENANCE_AUDIT_COMPLETED",
    "Block 4E evidence incomplete",
)
require(
    k["evaluation_site_count"] == 2
    and k["synthetic_numeric_token_tests_passed"] == 11,
    "Prior input-trust evidence incomplete",
)

for record in (k, j, e):
    require(
        record["optimizer_steps"] == 0
        and record["training_readiness"] is False
        and record["live_rollout_authorized"] is False
        and record["adapter_conditioning_authorized"] is False,
        "Scientific restrictions changed",
    )
    require(
        all(
            record["gates"][gate] == "UNVERIFIED"
            for gate in ("G5", "G6", "G7")
        ),
        "Research gate unexpectedly promoted",
    )

print("PASS: baseline d710f7d verified")
print("PASS: Blocks 4E, 4J and 4K evidence verified")
print("PASS: exactly one untracked Block 4L script")
print("PASS: scientific restrictions preserved")


section("1. VERIFY TWO PINNED EVALUATION BOUNDARIES")

source_root = Path(k["source_root"]).resolve()

require(
    source_root.is_dir()
    and source_root.name == "libero"
    and source_root == Path(j["source_root"]).resolve(),
    "LIBERO source root mismatch",
)

boundary_records = {}

for relative, (owner_name, line_number) in EVALUATION_SITES.items():
    path = source_root / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(source_root),
        "Invalid source path: " + relative,
    )

    raw = path.read_bytes()

    require(
        len(raw) < 1_000_000,
        "Unexpected source size",
    )
    require(
        digest(raw)
        == k["source_evaluation_sites"][relative]["source_sha256"]
        == j["source_sha256"][relative],
        "LIBERO source fingerprint mismatch: " + relative,
    )

    source = raw.decode("utf-8")
    lines = source.splitlines()
    tree = ast.parse(source, filename=relative)
    owner = find_function(tree, owner_name)

    eval_calls = [
        node
        for node in ast.walk(owner)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "eval"
        )
    ]

    require(
        len(eval_calls) == 1
        and eval_calls[0].lineno == line_number,
        "Pinned evaluation expression changed",
    )

    call = eval_calls[0]

    arguments = [
        ast.unparse(argument)
        for argument in call.args
    ]

    require(
        arguments[0]
        == k["source_evaluation_sites"][relative][
            "eval_first_argument_expression"
        ],
        "Evaluation input argument differs from Block 4K",
    )

    record = {
        "file": relative,
        "sha256": digest(raw),
        "owner_function": owner_name,
        "owner_arguments": [
            argument.arg
            for argument in owner.args.posonlyargs
            + owner.args.args
            + owner.args.kwonlyargs
        ],
        "eval_line": line_number,
        "eval_arguments": arguments,
        "source_excerpt":
            source_excerpt(lines, line_number),
        "input_validation_verified": False,
        "eval_executed": False,
    }

    boundary_records[relative] = record

    print()
    print("SOURCE:", relative)
    print("FUNCTION:", owner_name)
    print("EVALUATION INPUT:", arguments[0])

    for entry in record["source_excerpt"]:
        print(
            "  L" + str(entry["line"]),
            entry["source"].strip(),
        )

print()
print("PASS: 2/2 pinned source boundaries verified")
print("PASS: no LIBERO eval executed")


section("2. INSPECT CANDIDATE BDDL YAW TOKEN SOURCE")

bddl_path = Path(b["bddl_path"]).resolve()

require(
    bddl_path.is_file()
    and not bddl_path.is_symlink(),
    "BDDL candidate missing",
)

raw_bddl = bddl_path.read_bytes()

require(
    len(raw_bddl) <= 200_000
    and digest(raw_bddl) == BDDL_SHA256,
    "Candidate BDDL fingerprint mismatch",
)

bddl_text = raw_bddl.decode("utf-8")

yaw_markers = list(
    re.finditer(r":yaw_rotation\b", bddl_text)
)

require(
    len(yaw_markers) == 1,
    "Expected one textual yaw declaration",
)

marker = yaw_markers[0]
yaw_context = bddl_text[
    marker.start():marker.start() + 190
]

after_marker = bddl_text[
    marker.end():marker.end() + 190
]

tokens = re.findall(
    r"\(|\)|[^\s()]+",
    after_marker,
)

raw_yaw_tokens = [
    token for token in tokens
    if token not in ("(", ")")
][:2]

require(
    len(raw_yaw_tokens) == 2,
    "Unable to isolate two candidate yaw tokens",
)

lexical_valid = all(
    numeric_token(token)
    for token in raw_yaw_tokens
)

recorded_pair = k[
    "recorded_bddl_yaw_regions"
]["cabinet_region"][0]

values_match = (
    lexical_valid
    and all(
        isclose(
            float(token),
            recorded,
            rel_tol=0,
            abs_tol=1e-12,
        )
        for token, recorded
        in zip(raw_yaw_tokens, recorded_pair)
    )
)

print("BDDL SHA256:", digest(raw_bddl))
print("Textual yaw declarations:", len(yaw_markers))
print("Declaration excerpt:", repr(yaw_context))
print("First two raw tokens:", raw_yaw_tokens)
print("Strict numeric lexical check:", lexical_valid)
print("Recorded numeric pair:", recorded_pair)
print("Numeric correspondence:", values_match)

yaw_evidence = {
    "bddl_sha256": digest(raw_bddl),
    "yaw_declaration_count": len(yaw_markers),
    "declaration_excerpt": yaw_context,
    "first_two_raw_tokens": raw_yaw_tokens,
    "strict_numeric_tokens": lexical_valid,
    "matches_prior_numeric_pair": bool(values_match),
    "prior_recorded_numeric_pair": recorded_pair,
    "candidate_bddl_content_verified": True,
    "historical_task_identity_verified": False,
    "bddl_parser_executed": False,
}

print("PASS: candidate BDDL read without parser execution")
print("LIMITATION: yaw-text correspondence is not input-safety proof")
print("LIMITATION: historical BDDL identity UNVERIFIED")


section("3. INVENTORY STATIC REGISTRY CALL SITES")

python_files = sorted(
    path
    for path in source_root.rglob("*.py")
    if path.is_file()
    and not path.is_symlink()
    and "__pycache__" not in path.parts
)

require(
    0 < len(python_files) <= 1200,
    "Unexpected source-tree scan size",
)

registry_calls = []
parse_failures = []

for path in python_files:
    relative = str(path.relative_to(source_root))
    raw = path.read_bytes()

    if len(raw) > 1_000_000:
        parse_failures.append({
            "file": relative,
            "reason": "source_size_limit",
        })
        continue

    try:
        tree = ast.parse(
            raw.decode("utf-8"),
            filename=relative,
        )
    except (SyntaxError, UnicodeDecodeError):
        parse_failures.append({
            "file": relative,
            "reason": "static_parse_failure",
        })
        continue

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        callee = ast.unparse(node.func)

        if callee.split(".")[-1] != "update_region_samplers":
            continue

        registry_calls.append({
            "file": relative,
            "source_sha256": digest(raw),
            "line": node.lineno,
            "callee": callee,
            "positional_arguments": [
                ast.unparse(arg)[:240]
                for arg in node.args
            ],
            "keyword_arguments": {
                kw.arg: ast.unparse(kw.value)[:240]
                for kw in node.keywords
                if kw.arg is not None
            },
            "runtime_call_verified": False,
        })

registry_calls.sort(
    key=lambda entry: (
        entry["file"],
        entry["line"],
    )
)

print("Local Python files scanned:", len(python_files))
print("Static registration calls found:", len(registry_calls))
print("Static parse/size omissions:", len(parse_failures))

for entry in registry_calls[:35]:
    print()
    print(
        "CALL:",
        entry["file"],
        "line",
        entry["line"],
    )
    print("  Callee:", entry["callee"])
    print(
        "  Positional arguments:",
        entry["positional_arguments"],
    )
    print(
        "  Keyword arguments:",
        entry["keyword_arguments"],
    )

print("PASS: source-level registry references inventoried")
print("LIMITATION: dynamic invocations cannot be ruled out")


section("4. INSPECT REGISTRY DEFINITION STRUCTURE")

registry_path = source_root / "envs/regions/__init__.py"
registry_tree = ast.parse(
    registry_path.read_text(encoding="utf-8"),
    filename="envs/regions/__init__.py",
)

registry_assignments = []

for node in registry_tree.body:
    if not isinstance(node, ast.Assign):
        continue

    if not any(
        isinstance(target, ast.Name)
        and target.id == "REGION_SAMPLERS"
        for target in node.targets
    ):
        continue

    registry_assignments.append({
        "line": node.lineno,
        "expression": ast.unparse(node.value)[:900],
    })

require(
    registry_assignments,
    "REGION_SAMPLERS declaration not located",
)

print("REGION_SAMPLERS declarations:", len(registry_assignments))

for entry in registry_assignments:
    print(
        "  L" + str(entry["line"]),
        entry["expression"],
    )

print("PASS: registry declaration syntax recorded")
print("LIMITATION: registry contents were not initialized")


section("5. INDEPENDENT SYNTHETIC IDENTIFIER CONTROLS")

synthetic_identifiers = {
    "tabletop_module": (
        "libero_tabletop_manipulation", True
    ),
    "sampler_class": (
        "TableRegionSampler", True
    ),
    "simple_identifier": ("Region1", True),
    "dotted_reference": (
        "module.ClassName", False
    ),
    "function_call": (
        "ClassName()", False
    ),
    "dunder_reference": (
        "__import__", False
    ),
    "dunder_attribute": (
        "obj.__class__", False
    ),
    "quoted_expression": (
        "'ClassName'", False
    ),
    "whitespace": (
        "Class Name", False
    ),
    "operator_expression": (
        "a+b", False
    ),
}

synthetic_results = {}

for name, (value, expected) in synthetic_identifiers.items():
    accepted = identifier_token(value)

    require(
        accepted is expected,
        "Independent identifier test failed: " + name,
    )

    synthetic_results[name] = {
        "token": value,
        "expected": expected,
        "accepted": accepted,
        "passed": True,
        "libero_registry_executed": False,
    }

    print(
        "PASS:",
        name,
        "=>",
        "ACCEPT" if accepted else "REJECT",
    )

print("PASS: ten independent identifier controls")
print("LIMITATION: syntactic validation is not an allowlist")
print("LIMITATION: LIBERO registration trust UNVERIFIED")


section("6. PRESERVE RECONSTRUCTION DEPENDENCIES")

nodes = {
    item["id"]: item
    for item in j["dependency_graph"]
}

require(
    len(nodes) == 21,
    "Reconstruction dependency graph changed",
)

require(
    nodes["dynamic_evaluation_safety"]["status"]
    == "OPEN",
    "Dynamic-evaluation dependency was promoted",
)

require(
    nodes["live_libero_rollout"]["status"]
    == "NOT_AUTHORIZED",
    "Rollout incorrectly authorized",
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
    "Dependency status counts changed",
)

print("Static-supported nodes:", counts["STATIC_SUPPORTED"])
print("Open verification nodes:", counts["OPEN"])
print("Not-authorized nodes:", counts["NOT_AUTHORIZED"])

print("Historical task identity: UNVERIFIED")
print("Historical source identity: UNVERIFIED")
print("Dynamic-evaluation input safety: UNVERIFIED")
print("Runtime coordinate-frame equivalence: UNVERIFIED")
print("Recorded initialization parity: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE STRUCTURED BLOCK 4L EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "static_bddl_yaw_and_sampler_registry_boundaries",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "STATIC_YAW_REGISTRY_BOUNDARY_AUDIT_COMPLETED",
    "prior_block4k_verified": True,
    "source_root": str(source_root),
    "evaluation_boundaries": boundary_records,
    "evaluation_site_count": 2,
    "bddl_yaw_token_evidence": yaw_evidence,
    "registry_python_files_scanned": len(python_files),
    "registry_static_call_references": registry_calls,
    "registry_static_call_count": len(registry_calls),
    "registry_scan_omissions": parse_failures,
    "registry_declarations": registry_assignments,
    "synthetic_identifier_controls": synthetic_results,
    "synthetic_identifier_tests_passed":
        len(synthetic_results),
    "dependency_status_counts": dict(counts),
    "source_fingerprints_verified": True,
    "historical_bddl_identity_verified": False,
    "historical_libero_source_identity_verified": False,
    "bddl_yaw_runtime_parser_verified": False,
    "sampler_registry_runtime_input_trust_verified": False,
    "dynamic_evaluation_input_safety_verified": False,
    "dynamic_evaluation_exploitability_verified": False,
    "dynamic_evaluation_executed": False,
    "registry_registration_executed": False,
    "safe_parser_implemented": False,
    "coordinate_frame_equivalence_verified": False,
    "runtime_initialization_parity_verified": False,
    "controller_action_compatibility_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "non_oracle_reasoning_generator_verified": False,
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
    "Unexpected research-artifact scope after audit",
)
require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline unexpectedly changed",
)

print("PASS: Block 4L evidence saved")
print("PASS: exactly two untracked research artifacts")
print("PASS: previously committed research unchanged")
print("PASS: original demonstration HDF5 not opened")
print("PASS: no LIBERO/MuJoCo execution")
print("PASS: no dynamic evaluation executed")
print("PASS: no policy inference or robot actions")
print("PASS: no optimizer or training")
print("PASS: dynamic-evaluation safety remains UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: LIBERO rollout NOT AUTHORIZED")
print("PASS: adapter conditioning DENIED")
print("PASS: commit and push deferred for review")

section("DAY 39 BLOCK 4L INPUT-BOUNDARY AUDIT COMPLETE")
