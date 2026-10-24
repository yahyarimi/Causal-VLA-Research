"""Day 39 Block 4G — targeted static LIBERO source-path audit.

Analyze AST definitions, call references, relevant source
statements, and dynamic-evaluation sites in the local
LIBERO implementation.

All investigated LIBERO modules are read as text only.
No LIBERO/robosuite/MuJoCo imports or function execution.
No demonstration state, observation, or action values.
No model inference, adapter, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "b4dabad"

SCRIPT = "experiments/day39/04g_audit_tabletop_source_path.py"
OUTPUT = "outputs/day39/04g_tabletop_source_path.json"

PRIOR_F = "outputs/day39/04f_libero_region_source.json"
PRIOR_E = "outputs/day39/04e_region_geometry_provenance.json"

TARGETS = {
    "envs/bddl_utils.py": [
        "get_regions",
        "robosuite_parse_problem",
    ],
    "envs/bddl_base_domain.py": [
        "BDDLBaseDomain.__init__",
        "BDDLBaseDomain._setup_placement_initializer",
        "BDDLBaseDomain._add_placement_initializer",
    ],
    "envs/problems/libero_tabletop_manipulation.py": [
        "Libero_Tabletop_Manipulation.__init__",
        "Libero_Tabletop_Manipulation._load_sites_in_arena",
    ],
    "envs/regions/base_region_sampler.py": [
        "MultiRegionRandomSampler.__init__",
        "MultiRegionRandomSampler.sample",
    ],
    "envs/regions/workspace_region_sampler.py": [
        "TableRegionSampler.__init__",
        "TableRegionSampler._sample_quat",
    ],
    "envs/objects/target_zones.py": [
        "TargetZone.__init__",
    ],
    "envs/objects/site_object.py": [
        "SiteObject.__init__",
    ],
    "envs/regions/__init__.py": [
        "get_region_samplers",
    ],
}

SOURCE_TERMS = re.compile(
    r"region|range|rectangle|sampler|target|"
    r"site|rotation|yaw|position|offset|"
    r"bddl|parse_problem|eval\(",
    flags=re.IGNORECASE,
)

STATIC_EDGES = [
    (
        "envs/bddl_base_domain.py",
        "BDDLBaseDomain.__init__",
        "robosuite_parse_problem",
    ),
    (
        "envs/bddl_utils.py",
        "robosuite_parse_problem",
        "get_regions",
    ),
    (
        "envs/bddl_base_domain.py",
        "BDDLBaseDomain._add_placement_initializer",
        "rectangle2xyrange",
    ),
    (
        "envs/problems/libero_tabletop_manipulation.py",
        "Libero_Tabletop_Manipulation._load_sites_in_arena",
        "TargetZone",
    ),
    (
        "envs/bddl_base_domain.py",
        "BDDLBaseDomain._setup_placement_initializer",
        "SequentialCompositeSampler",
    ),
]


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


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


def digest(data):
    return sha256(data).hexdigest()


def locate_symbol(tree, qualified_name):
    """Resolve a declared class/function by static AST name."""
    current = tree

    for part in qualified_name.split("."):
        candidates = [
            node
            for node in getattr(current, "body", [])
            if isinstance(
                node,
                (
                    ast.ClassDef,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                ),
            )
            and node.name == part
        ]

        if len(candidates) != 1:
            return None

        current = candidates[0]

    return current


def static_calls(node):
    """Record AST call expressions; do not invoke any calls."""
    calls = []

    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue

        expression = ast.unparse(child.func)

        calls.append({
            "line": child.lineno,
            "callee_expression": expression[:180],
            "callee_terminal_name":
                expression.split(".")[-1],
        })

    calls.sort(
        key=lambda item: (
            item["line"],
            item["callee_expression"],
        )
    )

    return calls


def interesting_lines(node, lines, limit=20):
    selected = []

    first = node.lineno
    last = getattr(node, "end_lineno", first)

    for lineno in range(first, min(last, len(lines)) + 1):
        content = lines[lineno - 1].strip()

        if not content or not SOURCE_TERMS.search(content):
            continue

        selected.append({
            "line": lineno,
            "source": content[:220],
        })

        if len(selected) >= limit:
            break

    return selected


def analyze_symbol(name, tree, lines):
    node = locate_symbol(tree, name)

    if node is None:
        return {
            "name": name,
            "found": False,
        }

    calls = static_calls(node)

    return {
        "name": name,
        "found": True,
        "node_kind": type(node).__name__,
        "start_line": node.lineno,
        "end_line": getattr(node, "end_lineno", node.lineno),
        "argument_signature": (
            ast.unparse(node.args)
            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef),
            )
            else None
        ),
        "call_count": len(calls),
        "call_references": calls[:100],
        "calls_truncated": len(calls) > 100,
        "relevant_source_statements":
            interesting_lines(node, lines),
        "definition_executed": False,
    }


def find_dynamic_evaluation(tree):
    """Locate eval/exec/compile call syntax without executing."""
    findings = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if not isinstance(node.func, ast.Name):
            continue

        if node.func.id not in {"eval", "exec", "compile"}:
            continue

        findings.append({
            "function": node.func.id,
            "line": node.lineno,
            "argument_count": len(node.args),
            "execution_performed": False,
            "input_trust_assessed": False,
            "exploitability_assessed": False,
        })

    return sorted(
        findings,
        key=lambda item: item["line"],
    )


section("DAY 39 BLOCK 4G — SOURCE-PATH PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 4F closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "Remote synchronization mismatch",
)

require(
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree scope: "
    + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4G evidence",
)

require(
    Path(sys.prefix).name == "smolvla_local",
    "Run inside smolvla_local",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

f = json.loads(
    (ROOT / PRIOR_F).read_text(encoding="utf-8")
)

e = json.loads(
    (ROOT / PRIOR_E).read_text(encoding="utf-8")
)

require(
    f["status"]
    == "STATIC_LIBERO_REGION_SOURCE_AUDIT_COMPLETED",
    "Block 4F evidence incomplete",
)

require(
    f["baseline_commit"] == "703de2c",
    "Block 4F evidence baseline mismatch",
)

require(
    e["status"]
    == "STATIC_REGION_GEOMETRY_PROVENANCE_AUDIT_COMPLETED",
    "Block 4E evidence incomplete",
)

require(
    f["python_files_scanned"] == 56
    and f["selected_source_file_count"] == 18,
    "Prior source inventory incomplete",
)

require(
    e["bddl_region_count"] == 16
    and e["xml_region_site_name_matches"] == 16,
    "Prior region inventory incomplete",
)

for record in (e, f):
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
        "Research gate incorrectly promoted",
    )

print("PASS: baseline b4dabad verified")
print("PASS: Blocks 4E and 4F evidence verified")
print("PASS: exact new research-artifact scope")
print("PASS: scientific restrictions preserved")


section("1. VERIFY LOCAL SOURCE FILE FINGERPRINTS")

source_root = Path(f["source_root"]).resolve()

require(
    source_root.is_dir()
    and source_root.name == "libero",
    "Local LIBERO source root missing",
)

prior_sources = {
    item["path"]: item["sha256"]
    for item in f["selected_source_evidence"]
}

require(
    set(TARGETS).issubset(set(prior_sources)),
    "Required source not included in Block 4F provenance",
)

source_data = {}

for relative in TARGETS:
    path = source_root / relative

    require(
        path.is_file()
        and not path.is_symlink(),
        "Missing local source: " + relative,
    )

    require(
        path.resolve().is_relative_to(source_root),
        "Source path escapes local LIBERO root",
    )

    raw = path.read_bytes()

    require(
        len(raw) <= 1_000_000,
        "Source size exceeds read-only audit limit",
    )

    require(
        digest(raw) == prior_sources[relative],
        "Local source changed since Block 4F: " + relative,
    )

    text = raw.decode("utf-8")
    tree = ast.parse(text, filename=relative)

    source_data[relative] = {
        "tree": tree,
        "lines": text.splitlines(),
        "sha256": digest(raw),
    }

    print("PASS:", relative)

print("PASS: all eight targeted source files unchanged")
print("PASS: Python source parsed without import or execution")


section("2. INSPECT TARGETED FUNCTION DEFINITIONS")

symbol_results = {}
missing = []

for relative, requested_symbols in TARGETS.items():
    source = source_data[relative]
    entries = []

    print()
    print("SOURCE:", relative)

    for name in requested_symbols:
        result = analyze_symbol(
            name,
            source["tree"],
            source["lines"],
        )

        entries.append(result)

        if not result["found"]:
            missing.append(relative + ":" + name)
            print("UNRESOLVED SYMBOL:", name)
            continue

        print(
            "PASS:",
            name,
            "| lines",
            result["start_line"],
            "-",
            result["end_line"],
            "| AST calls:",
            result["call_count"],
        )

        for item in result["relevant_source_statements"][:8]:
            print(
                "  L" + str(item["line"]),
                item["source"],
            )

    symbol_results[relative] = entries

require(
    not missing,
    "Required source symbols missing: " + repr(missing),
)

symbol_count = sum(
    len(entries)
    for entries in symbol_results.values()
)

print()
print("PASS: all", symbol_count, "targeted symbols located")
print("LIMITATION: AST definitions do not prove runtime invocation")


section("3. TRACE STATIC CALL REFERENCES")

edge_results = []

for relative, owner, expected_terminal in STATIC_EDGES:
    entry = next(
        item
        for item in symbol_results[relative]
        if item["name"] == owner
    )

    matches = [
        item
        for item in entry["call_references"]
        if item["callee_terminal_name"] == expected_terminal
    ]

    outcome = {
        "source_file": relative,
        "source_symbol": owner,
        "expected_callee_terminal": expected_terminal,
        "static_call_references_found": bool(matches),
        "matching_references": matches,
        "runtime_call_executed": False,
        "historical_call_path_verified": False,
    }

    edge_results.append(outcome)

    print()
    print("SOURCE SYMBOL:", owner)
    print("CALLEE:", expected_terminal)

    if matches:
        for item in matches[:5]:
            print(
                "  STATIC REFERENCE:",
                item["callee_expression"],
                "at line",
                item["line"],
            )
    else:
        print("  NO DIRECT AST CALL FOUND IN INSPECTED SYMBOL")

print()
print(
    "Direct call-reference edges found:",
    sum(
        item["static_call_references_found"]
        for item in edge_results
    ),
    "/",
    len(edge_results),
)

print("LIMITATION: dynamic dispatch and runtime behavior unverified")


section("4. AUDIT DYNAMIC EVALUATION REFERENCES")

dynamic_results = {}
total_eval = 0

for relative, source in source_data.items():
    findings = find_dynamic_evaluation(source["tree"])

    dynamic_results[relative] = findings
    total_eval += len(findings)

    for finding in findings:
        print(
            "STATIC DYNAMIC-EVALUATION REFERENCE:",
            relative,
            "line",
            finding["line"],
            "function",
            finding["function"],
        )

print()
print("Total eval/exec/compile call references:", total_eval)

print("PASS: dynamic-evaluation sites inventoried statically")
print("LIMITATION: input trust and exploitability NOT ASSESSED")
print("PASS: no dynamic-evaluation function invoked")


section("5. RECORD SCIENTIFIC INTERPRETATION")

print("Targeted source fingerprints: VERIFIED")
print("Targeted AST function definitions: LOCATED")
print("Static call references: RECORDED")
print("Dynamic-evaluation references: RECORDED")

print("Actual runtime call-path execution: UNVERIFIED")
print("Historically used LIBERO source version: UNVERIFIED")
print("BDDL parser runtime behavior: UNVERIFIED")
print("BDDL/XML coordinate-frame equivalence: UNVERIFIED")
print("MuJoCo inherited defaults: UNRESOLVED")
print("Original simulator reconstruction: UNVERIFIED")
print("Original BDDL task identity: UNVERIFIED")
print("Recorded initial-state restoration: UNVERIFIED")
print("Live causal reasoning-action faithfulness: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED BLOCK 4G EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "targeted_libero_tabletop_source_path_audit",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "STATIC_TABLETOP_SOURCE_PATH_AUDIT_COMPLETED",
    "prior_block4f_verified": True,
    "libero_source_root": str(source_root),
    "targeted_source_file_count": len(TARGETS),
    "targeted_symbol_count": symbol_count,
    "source_sha256": {
        relative: source["sha256"]
        for relative, source in source_data.items()
    },
    "targeted_symbol_results": symbol_results,
    "static_call_reference_results": edge_results,
    "static_call_reference_edges_found": sum(
        item["static_call_references_found"]
        for item in edge_results
    ),
    "static_call_reference_edges_examined": len(edge_results),
    "dynamic_evaluation_references": dynamic_results,
    "dynamic_evaluation_reference_count": total_eval,
    "targeted_ast_definitions_verified": True,
    "static_call_references_recorded": True,
    "dynamic_evaluation_executed": False,
    "dynamic_evaluation_input_safety_verified": False,
    "static_source_runtime_call_path_verified": False,
    "historical_libero_source_identity_verified": False,
    "bddl_parser_runtime_behavior_verified": False,
    "coordinate_frame_equivalence_verified": False,
    "mujoco_inherited_defaults_resolved": False,
    "original_bddl_equivalence_verified": False,
    "bddl_xml_semantic_consistency_verified": False,
    "runtime_initialization_parity_verified": False,
    "live_causal_reasoning_action_faithfulness_verified": False,
    "integrated_runtime_compatibility_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "original_observation_values_read": False,
    "original_state_values_read": False,
    "original_init_state_values_read": False,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "libero_runtime_modules_imported": False,
    "simulator_model_loaded": False,
    "simulator_environment_created": False,
    "simulator_actions_executed": False,
    "packages_installed_or_modified": False,
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
    "libero_task_success_evaluated": False,
    "non_oracle_reasoning_generator_verified": False,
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
    "Unexpected research artifact scope",
)

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline unexpectedly changed",
)

print("PASS: Block 4G evidence saved")
print("PASS: exactly two new research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: no LIBERO or simulator source executed")
print("PASS: no demonstration observations/states/actions read")
print("PASS: no policy inference, optimizer or training")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: adapter conditioning remains DENIED")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 4G SOURCE-PATH AUDIT COMPLETE")
