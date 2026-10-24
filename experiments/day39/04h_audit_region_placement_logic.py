"""Day 39 Block 4H — static region conversion and placement logic.

Inspect local LIBERO source without importing its modules.

Scope:
- rectangle2xyrange definition discovery
- BDDL region conversion and placement setup
- tabletop region-site construction
- workspace and reference offsets
- rotation and sampling decisions
- dynamic-evaluation syntax inventory

No simulator, robot, policy, optimizer or training.
No recorded observation, state, init_state or action values.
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
BASELINE = "71b293a"

SCRIPT = "experiments/day39/04h_audit_region_placement_logic.py"
OUTPUT = "outputs/day39/04h_region_placement_logic.json"

PRIOR_G = "outputs/day39/04g_tabletop_source_path.json"
PRIOR_F = "outputs/day39/04f_libero_region_source.json"
PRIOR_E = "outputs/day39/04e_region_geometry_provenance.json"

FOCUS = {
    "envs/bddl_utils.py": [
        "get_regions",
    ],
    "envs/bddl_base_domain.py": [
        "BDDLBaseDomain.__init__",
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
}

TERMS = re.compile(
    r"rectangle2xyrange|x_ranges|y_ranges|"
    r"workspace_offset|table_offset|reference_pos|"
    r"base_offset|z_offset|rotation|yaw|"
    r"TargetZone|zone_centroid|site_size|"
    r"site_pos|placement|sampler|"
    r"regions|ranges|sample|eval\(",
    re.IGNORECASE,
)

EXCLUDED_DIRS = {
    ".git", "__pycache__", "bddl_files",
    "assets", "datasets", "models",
    "checkpoints", "tests",
}

MAX_FILES = 1200
MAX_SOURCE_BYTES = 1_000_000
MAX_STATEMENTS = 100
MAX_CALLS = 100
MAX_SOURCE_LINES = 200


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


def digest(raw):
    return sha256(raw).hexdigest()


def locate_symbol(tree, name):
    current = tree

    for component in name.split("."):
        matches = [
            child
            for child in getattr(current, "body", [])
            if isinstance(
                child,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                ),
            )
            and child.name == component
        ]

        if len(matches) != 1:
            return None

        current = matches[0]

    return current


def source_span(node, lines):
    start = node.lineno
    end = getattr(node, "end_lineno", start)

    excerpt_end = min(
        end,
        start + MAX_SOURCE_LINES - 1,
    )

    return {
        "start_line": start,
        "end_line": end,
        "excerpt_truncated": excerpt_end < end,
        "source_lines": [
            {
                "line": index,
                "text": lines[index - 1],
            }
            for index in range(
                start,
                min(excerpt_end, len(lines)) + 1,
            )
        ],
    }


def ast_node_inventory(node):
    statements = []
    calls = []
    evaluations = []

    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            callee = ast.unparse(child.func)

            calls.append({
                "line": child.lineno,
                "callee": callee[:180],
            })

            if (
                isinstance(child.func, ast.Name)
                and child.func.id in {
                    "eval", "exec", "compile",
                }
            ):
                evaluations.append({
                    "line": child.lineno,
                    "function": child.func.id,
                    "argument_expressions": [
                        ast.unparse(argument)[:200]
                        for argument in child.args
                    ],
                    "executed": False,
                    "input_trust_verified": False,
                })

        if not isinstance(
            child,
            (
                ast.If,
                ast.For,
                ast.While,
                ast.Assert,
                ast.Assign,
                ast.AnnAssign,
                ast.AugAssign,
                ast.Return,
                ast.Try,
                ast.With,
            ),
        ):
            continue

        if isinstance(child, (ast.If, ast.While)):
            expression = ast.unparse(child.test)
        elif isinstance(child, ast.For):
            expression = (
                ast.unparse(child.target)
                + " in "
                + ast.unparse(child.iter)
            )
        elif isinstance(child, ast.Assert):
            expression = ast.unparse(child.test)
        elif isinstance(child, ast.Assign):
            expression = (
                ", ".join(
                    ast.unparse(target)
                    for target in child.targets
                )
                + " = "
                + ast.unparse(child.value)
            )
        elif isinstance(child, ast.AnnAssign):
            expression = ast.unparse(child)
        elif isinstance(child, ast.AugAssign):
            expression = ast.unparse(child)
        elif isinstance(child, ast.Return):
            expression = (
                ast.unparse(child.value)
                if child.value is not None
                else "None"
            )
        else:
            expression = type(child).__name__

        statements.append({
            "line": child.lineno,
            "kind": type(child).__name__,
            "expression": expression[:320],
        })

    statements.sort(
        key=lambda item: (
            item["line"],
            item["kind"],
        )
    )
    calls.sort(
        key=lambda item: (
            item["line"],
            item["callee"],
        )
    )

    return {
        "statement_count": len(statements),
        "statements": statements[:MAX_STATEMENTS],
        "statements_truncated":
            len(statements) > MAX_STATEMENTS,
        "call_count": len(calls),
        "calls": calls[:MAX_CALLS],
        "calls_truncated": len(calls) > MAX_CALLS,
        "dynamic_evaluation_calls": evaluations,
    }


def describe_function(node, lines):
    start = node.lineno
    end = getattr(node, "end_lineno", start)

    relevant_lines = []

    for index in range(start, min(end, len(lines)) + 1):
        content = lines[index - 1]

        if TERMS.search(content):
            relevant_lines.append({
                "line": index,
                "text": content.strip()[:260],
            })

    return {
        "found": True,
        "start_line": start,
        "end_line": end,
        "source": source_span(node, lines),
        "ast": ast_node_inventory(node),
        "relevant_line_count": len(relevant_lines),
        "relevant_lines": relevant_lines[:65],
        "relevant_lines_truncated":
            len(relevant_lines) > 65,
        "source_executed": False,
    }


def discover_named_functions(source_root, function_name):
    """Locate definitions using static AST parsing only."""
    files = []

    for path in source_root.rglob("*.py"):
        if path.is_symlink() or not path.is_file():
            continue

        relative = path.relative_to(source_root)

        if any(
            part in EXCLUDED_DIRS
            for part in relative.parts[:-1]
        ):
            continue

        files.append(path)

    files.sort()

    require(
        0 < len(files) <= MAX_FILES,
        "Source discovery exceeded safety bounds",
    )

    definitions = []
    skipped = []

    for path in files:
        raw = path.read_bytes()
        relative = str(path.relative_to(source_root))

        if len(raw) > MAX_SOURCE_BYTES:
            skipped.append({
                "path": relative,
                "reason": "oversized",
            })
            continue

        try:
            source = raw.decode("utf-8")
            tree = ast.parse(source, filename=relative)
        except (UnicodeDecodeError, SyntaxError):
            skipped.append({
                "path": relative,
                "reason": "decode_or_parse_failure",
            })
            continue

        lines = source.splitlines()

        for node in ast.walk(tree):
            if not isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                ),
            ):
                continue

            if node.name != function_name:
                continue

            definitions.append({
                "file": relative,
                "source_sha256": digest(raw),
                "definition": describe_function(
                    node, lines
                ),
            })

    return {
        "python_files_scanned": len(files),
        "function_name": function_name,
        "definitions": definitions,
        "skipped_sources": skipped,
    }


section("DAY 39 BLOCK 4H — GEOMETRY/PLACEMENT PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 4G closing commit",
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
    status() == {"?? " + SCRIPT},
    "Unexpected research-artifact scope: "
    + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4H evidence",
)

require(
    Path(sys.prefix).name == "smolvla_local",
    "Run inside smolvla_local",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

g = json.loads(
    (ROOT / PRIOR_G).read_text(encoding="utf-8")
)
f = json.loads(
    (ROOT / PRIOR_F).read_text(encoding="utf-8")
)
e = json.loads(
    (ROOT / PRIOR_E).read_text(encoding="utf-8")
)

require(
    g["status"]
    == "STATIC_TABLETOP_SOURCE_PATH_AUDIT_COMPLETED",
    "Block 4G evidence incomplete",
)

require(
    g["baseline_commit"] == "b4dabad",
    "Block 4G recorded baseline changed",
)

require(
    f["status"]
    == "STATIC_LIBERO_REGION_SOURCE_AUDIT_COMPLETED",
    "Block 4F evidence incomplete",
)

require(
    e["status"]
    == "STATIC_REGION_GEOMETRY_PROVENANCE_AUDIT_COMPLETED",
    "Block 4E evidence incomplete",
)

require(
    g["targeted_source_file_count"] == 8
    and g["targeted_symbol_count"] == 14,
    "Prior targeted source audit incomplete",
)

require(
    g["static_call_reference_edges_found"] == 5
    and g["static_call_reference_edges_examined"] == 5,
    "Prior call-reference inventory incomplete",
)

require(
    e["bddl_ranges_declared_count"] == 11
    and e["xml_region_site_name_matches"] == 16,
    "Prior geometry evidence incomplete",
)

for record in (e, f, g):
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
        "Scientific gate unexpectedly promoted",
    )

source_root = Path(g["libero_source_root"]).resolve()

require(
    source_root.is_dir()
    and source_root.name == "libero"
    and source_root == Path(f["source_root"]).resolve(),
    "Local LIBERO source root changed",
)

print("PASS: Git baseline 71b293a verified")
print("PASS: Blocks 4E–4G evidence verified")
print("PASS: exact new research-artifact scope")
print("PASS: scientific restrictions preserved")
print("PASS: local LIBERO source located")


section("1. DISCOVER rectangle2xyrange IMPLEMENTATION")

rectangle_discovery = discover_named_functions(
    source_root,
    "rectangle2xyrange",
)

definitions = rectangle_discovery["definitions"]

print(
    "Local Python files scanned:",
    rectangle_discovery["python_files_scanned"],
)
print(
    "rectangle2xyrange definitions found:",
    len(definitions),
)

for item in definitions:
    details = item["definition"]

    print()
    print("FUNCTION SOURCE:", item["file"])
    print("SOURCE SHA256:", item["source_sha256"])
    print(
        "FUNCTION LINES:",
        details["start_line"],
        "-",
        details["end_line"],
    )

    for line in details["source"]["source_lines"][:65]:
        print(
            "  L" + str(line["line"]),
            line["text"],
        )

if not definitions:
    print("UNRESOLVED: rectangle2xyrange definition not found")
    print("No implementation semantics inferred")

print("PASS: function discovery completed without imports")


section("2. VERIFY AND INSPECT TARGETED SOURCE FILES")

prior_hashes = g["source_sha256"]

require(
    set(FOCUS).issubset(set(prior_hashes)),
    "Target source absent from Block 4G evidence",
)

target_results = {}

for relative, symbols in FOCUS.items():
    path = source_root / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(source_root),
        "Missing or unsafe source: " + relative,
    )

    raw = path.read_bytes()

    require(
        len(raw) <= MAX_SOURCE_BYTES,
        "Unexpected large source: " + relative,
    )

    require(
        digest(raw) == prior_hashes[relative],
        "Source fingerprint changed: " + relative,
    )

    text = raw.decode("utf-8")
    lines = text.splitlines()
    tree = ast.parse(text, filename=relative)

    entries = {}

    for name in symbols:
        node = locate_symbol(tree, name)

        require(
            node is not None,
            "Target symbol missing: "
            + relative + ":" + name,
        )

        entries[name] = describe_function(node, lines)

    target_results[relative] = {
        "sha256": digest(raw),
        "functions": entries,
    }

    print("PASS:", relative)

print("PASS: six targeted source fingerprints unchanged")
print("PASS: target definitions inspected statically")


section("3. AUDIT TABLETOP REGION CONSTRUCTION")

tabletop = target_results[
    "envs/problems/libero_tabletop_manipulation.py"
]["functions"]

for name, details in tabletop.items():
    print()
    print("FUNCTION:", name)
    print(
        "Source lines:",
        details["start_line"],
        "-",
        details["end_line"],
    )

    for item in details["relevant_lines"][:35]:
        print(
            "  L" + str(item["line"]),
            item["text"],
        )

print()
print("PASS: tabletop site construction statements recorded")
print("PASS: tabletop workspace-offset references recorded")
print("LIMITATION: arena geometry was not constructed")


section("4. AUDIT BDDL PLACEMENT CONFIGURATION")

domain = target_results[
    "envs/bddl_base_domain.py"
]["functions"]

for name, details in domain.items():
    print()
    print("FUNCTION:", name)

    statements = details["ast"]["statements"]

    for item in statements:
        if TERMS.search(item["expression"]):
            print(
                "  L" + str(item["line"]),
                item["kind"],
                item["expression"][:220],
            )

print()
print("PASS: placement branches and assignments inventoried")
print("LIMITATION: no placement branch executed")


section("5. AUDIT SAMPLER AND ROTATION LOGIC")

for relative in (
    "envs/regions/base_region_sampler.py",
    "envs/regions/workspace_region_sampler.py",
):
    functions = target_results[relative]["functions"]

    for name, details in functions.items():
        print()
        print("FUNCTION:", name)

        for item in details["ast"]["statements"][:35]:
            print(
                "  L" + str(item["line"]),
                item["kind"],
                item["expression"][:200],
            )

print()
print("PASS: sampler condition syntax inventoried")
print("PASS: sampler rotation syntax inventoried")
print("LIMITATION: no random sampling performed")


section("6. AUDIT TARGET-ZONE NUMERICAL CONSTRUCTION")

zone = target_results[
    "envs/objects/target_zones.py"
]["functions"]["TargetZone.__init__"]

print("TargetZone.__init__ source statements:")

for item in zone["ast"]["statements"]:
    print(
        "  L" + str(item["line"]),
        item["kind"],
        item["expression"][:200],
    )

print("PASS: target-zone constructor syntax recorded")
print("LIMITATION: no TargetZone object constructed")


section("7. DOCUMENT DYNAMIC-EVALUATION RESTRICTIONS")

known_dynamic_calls = g["dynamic_evaluation_references"]

require(
    g["dynamic_evaluation_reference_count"] == 2,
    "Unexpected previous dynamic evaluation count",
)

for relative, entries in known_dynamic_calls.items():
    for item in entries:
        print(
            "STATIC EVALUATION SITE:",
            relative,
            "line",
            item["line"],
            item["function"],
        )

print("PASS: known dynamic-evaluation references retained")
print("PASS: neither eval reference executed")
print("Dynamic-evaluation input trust: UNVERIFIED")
print("Dynamic-evaluation exploitability: NOT ASSESSED")


section("8. PRESERVE SCIENTIFIC LIMITATIONS")

print("Static geometry-conversion source: INVENTORIED")
print("Tabletop region-site construction: INSPECTED")
print("Placement branch syntax: INSPECTED")
print("Sampler rotation conditions: INSPECTED")

print("Source-level call execution: NOT PERFORMED")
print("Historical LIBERO source identity: UNVERIFIED")
print("BDDL parser runtime behavior: UNVERIFIED")
print("BDDL/XML coordinate-frame equivalence: UNVERIFIED")
print("MuJoCo inherited defaults: UNRESOLVED")
print("World-space site geometry: NOT COMPUTED")
print("Original simulator reconstruction: UNVERIFIED")
print("Original task equivalence: UNVERIFIED")
print("Recorded initial-state restoration: UNVERIFIED")
print("Integrated SmolVLA/LIBERO runtime: UNVERIFIED")
print("Live causal reasoning-action faithfulness: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("9. SAVE STRUCTURED BLOCK 4H EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "static_geometry_conversion_placement_logic",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status":
        "STATIC_REGION_PLACEMENT_IMPLEMENTATION_AUDIT_COMPLETED",
    "prior_block4g_verified": True,
    "source_root": str(source_root),
    "rectangle2xyrange_discovery": rectangle_discovery,
    "targeted_source_file_count": len(FOCUS),
    "targeted_function_count": sum(
        len(names) for names in FOCUS.values()
    ),
    "targeted_source_results": target_results,
    "known_dynamic_evaluation_references":
        known_dynamic_calls,
    "known_dynamic_evaluation_reference_count": 2,
    "source_fingerprints_verified": True,
    "static_ast_inspection_completed": True,
    "rectangle2xyrange_executed": False,
    "bddl_parser_executed": False,
    "tabletop_site_construction_executed": False,
    "placement_sampler_executed": False,
    "random_sampling_executed": False,
    "dynamic_evaluation_executed": False,
    "dynamic_evaluation_input_safety_verified": False,
    "historical_libero_source_identity_verified": False,
    "source_runtime_call_path_verified": False,
    "bddl_parser_runtime_behavior_verified": False,
    "coordinate_frame_equivalence_verified": False,
    "mujoco_inherited_defaults_resolved": False,
    "compiled_site_world_positions_computed": False,
    "libero_region_runtime_semantics_verified": False,
    "original_bddl_equivalence_verified": False,
    "bddl_xml_semantic_consistency_verified": False,
    "runtime_initialization_parity_verified": False,
    "historical_asset_identity_verified": False,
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
    "Unexpected research artifact scope after audit",
)

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline changed",
)

print("PASS: Block 4H structured evidence saved")
print("PASS: exactly two new research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: no local LIBERO runtime execution")
print("PASS: no demonstration observation/state/action values read")
print("PASS: no policy inference or robot actions")
print("PASS: no optimizer or training")
print("PASS: historical task equivalence UNVERIFIED")
print("PASS: coordinate-frame equivalence UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: commit and push deferred for review")

section("DAY 39 BLOCK 4H STATIC IMPLEMENTATION AUDIT COMPLETE")
