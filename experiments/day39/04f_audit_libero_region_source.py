"""Day 39 Block 4F — static LIBERO region source-code audit.

Identify local Python functions and source references potentially
involved in BDDL region parsing, region-site generation, geometry
conversion and object placement.

Do not import or execute LIBERO, MuJoCo, robosuite or model code.
Do not read demonstration observation/state/action values.
Do not modify installed dependencies or source files.
"""

from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import ast
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "703de2c"

SCRIPT = "experiments/day39/04f_audit_libero_region_source.py"
OUTPUT = "outputs/day39/04f_libero_region_source.json"

A = "outputs/day39/04a_bddl_task_provenance.json"
E = "outputs/day39/04e_region_geometry_provenance.json"

BDDL_SHA256 = (
    "9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b"
)
XML_SHA256 = (
    "1442a29d61f2ab2ea6045406d44544ba5899223bb81902a3fa01a28e7edb8846"
)

MAX_SOURCE_FILES = 1200
MAX_FILE_BYTES = 1_000_000
MAX_SELECTED_FILES = 18
MAX_EXCERPTS_PER_FILE = 18

PATTERNS = {
    "bddl_region_parser":
        r"\bget_regions?\b|\bparse_bddl\b|\bget_region_dict\b",
    "bddl_region_definitions":
        r":regions\b|[\"']regions[\"']|regions_info",
    "bddl_coordinate_ranges":
        r":ranges\b|[\"']ranges[\"']|xy_region|region_ranges",
    "bddl_yaw_rotation":
        r"yaw_rotation",
    "region_sampler":
        r"region_sampler|region_samplers|region_kwargs",
    "region_target":
        r"region_target|target_region|region_name",
    "site_construction":
        r"add_site|site_kwargs|site_pos|site_size|SiteObject",
    "placement_sampler":
        r"UniformRandomSampler|SequentialCompositeSampler|"
        r"ObjectPositionSampler",
    "bddl_environment":
        r"bddl_file|bddl_base_domain|problem_info",
    "geometry_transform":
        r"rotation_matrix|transform_utils|convert_quat|"
        r"rotation_axis|reference_pos",
}

COMPILED = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in PATTERNS.items()
}

EXCLUDED_DIRECTORIES = {
    ".git",
    "__pycache__",
    "bddl_files",
    "datasets",
    "assets",
    "models",
    "checkpoints",
    "site-packages",
    "tests",
}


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


def code_owners(tree):
    """Create static class/function name and source-line inventory."""
    inventory = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            next_prefix = prefix

            if isinstance(
                child,
                (
                    ast.ClassDef,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                ),
            ):
                full_name = (
                    prefix + "." + child.name
                    if prefix else child.name
                )

                inventory.append({
                    "name": full_name,
                    "kind": type(child).__name__,
                    "start_line": child.lineno,
                    "end_line": getattr(
                        child,
                        "end_lineno",
                        child.lineno,
                    ),
                })

                next_prefix = full_name

            visit(child, next_prefix)

    visit(tree, "")

    return inventory


def enclosing_symbol(line_number, inventory):
    candidates = [
        entry
        for entry in inventory
        if (
            entry["start_line"] <= line_number
            <= entry["end_line"]
        )
    ]

    if not candidates:
        return None

    candidates.sort(
        key=lambda entry: (
            entry["end_line"] - entry["start_line"],
            -entry["start_line"],
        )
    )

    return candidates[0]["name"]


def analyze_file(path, source_root):
    raw = path.read_bytes()

    if len(raw) > MAX_FILE_BYTES:
        return {
            "path": str(path.relative_to(source_root)),
            "status": "SKIPPED_OVERSIZED",
            "bytes": len(raw),
            "matches": [],
        }

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {
            "path": str(path.relative_to(source_root)),
            "status": "SKIPPED_NON_UTF8",
            "bytes": len(raw),
            "matches": [],
        }

    lines = text.splitlines()
    syntax_status = "PARSED"
    inventory = []

    try:
        tree = ast.parse(text, filename=str(path))
        inventory = code_owners(tree)
    except SyntaxError:
        syntax_status = "SYNTAX_PARSE_UNAVAILABLE"

    matches = []

    for number, line in enumerate(lines, 1):
        matched = [
            label
            for label, pattern in COMPILED.items()
            if pattern.search(line)
        ]

        if not matched:
            continue

        matches.append({
            "line": number,
            "patterns": matched,
            "owner": enclosing_symbol(number, inventory),
            "source": line.strip()[:240],
        })

    distinct_patterns = {
        label
        for item in matches
        for label in item["patterns"]
    }

    path_string = str(path.relative_to(source_root))

    path_bonus = (
        12 if "bddl" in path_string.lower()
        else 8 if "region" in path_string.lower()
        else 5 if "placement" in path_string.lower()
        else 0
    )

    score = (
        5 * len(distinct_patterns)
        + min(len(matches), 35)
        + path_bonus
    )

    return {
        "path": path_string,
        "status": syntax_status,
        "sha256": digest(raw),
        "bytes": len(raw),
        "line_count": len(lines),
        "score": score,
        "matched_pattern_names": sorted(distinct_patterns),
        "match_count": len(matches),
        "matches": matches,
        "source_symbols": [
            entry
            for entry in inventory
            if (
                "region" in entry["name"].lower()
                or "sampler" in entry["name"].lower()
                or "bddl" in entry["name"].lower()
                or "site" in entry["name"].lower()
            )
        ][:100],
    }


section("DAY 39 BLOCK 4F — LIBERO SOURCE PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 4E closing commit",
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
    "Unexpected research-file scope: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4F evidence",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Run inside smolvla_local",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

a = json.loads(
    (ROOT / A).read_text(encoding="utf-8")
)
e = json.loads(
    (ROOT / E).read_text(encoding="utf-8")
)

require(
    a["status"]
    == "STATIC_BDDL_TASK_PROVENANCE_AUDIT_COMPLETED",
    "Block 4A provenance not verified",
)
require(
    e["status"]
    == "STATIC_REGION_GEOMETRY_PROVENANCE_AUDIT_COMPLETED",
    "Block 4E evidence not verified",
)
require(
    e["baseline_commit"] == "3317535",
    "Block 4E evidence baseline changed",
)
require(
    e["bddl_region_count"] == 16
    and e["xml_region_site_name_matches"] == 16,
    "Prior region inventory incomplete",
)
require(
    e["bddl_ranges_declared_count"] == 11,
    "Prior BDDL range inventory incomplete",
)
require(
    e["bddl_sha256"] == BDDL_SHA256
    and e["embedded_xml_sha256"] == XML_SHA256,
    "Prior source fingerprints changed",
)

for record in (a, e):
    require(
        record["optimizer_steps"] == 0
        and record["live_rollout_authorized"] is False
        and record["training_readiness"] is False
        and record["adapter_conditioning_authorized"] is False,
        "Scientific restrictions changed",
    )
    require(
        all(
            record["gates"][key] == "UNVERIFIED"
            for key in ("G5", "G6", "G7")
        ),
        "Scientific gate unexpectedly promoted",
    )

bddl_candidate = a["reference_candidates"][
    "recorded_name_candidate"
]["matches"]

require(
    len(bddl_candidate) == 1,
    "Unexpected BDDL candidate inventory",
)

bddl_path = Path(bddl_candidate[0]["path"]).resolve()

require(
    bddl_path.is_file()
    and digest(bddl_path.read_bytes()) == BDDL_SHA256,
    "Local BDDL provenance changed",
)

source_root = bddl_path.parents[2]

require(
    source_root.is_dir()
    and source_root.name == "libero"
    and (source_root / "envs").is_dir(),
    "Expected LIBERO Python source directory not found",
)

print("PASS: baseline 703de2c verified")
print("PASS: Blocks 4A and 4E evidence verified")
print("PASS: BDDL/XML provenance fingerprints preserved")
print("PASS: LIBERO source root located:", source_root)
print("PASS: exact untracked artifact scope")
print("PASS: no imports of LIBERO or simulator code")


section("1. INVENTORY LOCAL LIBERO PYTHON SOURCE FILES")

candidate_files = []

for path in source_root.rglob("*.py"):
    if path.is_symlink() or not path.is_file():
        continue

    relative = path.relative_to(source_root)

    if any(
        component in EXCLUDED_DIRECTORIES
        for component in relative.parts[:-1]
    ):
        continue

    candidate_files.append(path)

candidate_files = sorted(candidate_files)

require(
    candidate_files,
    "No local LIBERO Python source files identified",
)

require(
    len(candidate_files) <= MAX_SOURCE_FILES,
    "Source scan exceeds fixed read-only safety limit",
)

print("Local Python files found:", len(candidate_files))
print("Source root:", source_root)
print("PASS: bounded local source-file inventory")


section("2. FIND REGION CONSTRUCTION AND PARSING REFERENCES")

results = [
    analyze_file(path, source_root)
    for path in candidate_files
]

matched = [
    item
    for item in results
    if item.get("match_count", 0) > 0
]

matched.sort(
    key=lambda item: (
        -item["score"],
        item["path"],
    )
)

selected = matched[:MAX_SELECTED_FILES]

pattern_counts = Counter()

for item in matched:
    for occurrence in item["matches"]:
        pattern_counts.update(occurrence["patterns"])

print("Files with relevant source references:", len(matched))
print("Selected evidence files:", len(selected))
print("Source-reference pattern inventory:")

for name in PATTERNS:
    print(" ", name, ":", pattern_counts[name])

require(
    bool(matched),
    "No region-related source references found",
)

print("PASS: relevant LIBERO source references located")
print("LIMITATION: matching source text is not call-path proof")


section("3. INSPECT RANKED SOURCE FUNCTIONS AND CALL SITES")

summary = []

for rank, item in enumerate(selected, 1):
    print()
    print("SOURCE FILE", rank, ":", item["path"])
    print("  SHA256:", item["sha256"])
    print("  Static score:", item["score"])
    print("  Matching lines:", item["match_count"])
    print("  AST status:", item["status"])
    print("  Pattern classes:", item["matched_pattern_names"])

    excerpts = item["matches"][:MAX_EXCERPTS_PER_FILE]

    for excerpt in excerpts:
        print(
            "  L" + str(excerpt["line"]),
            "|",
            excerpt["owner"] or "<module>",
            "|",
            ",".join(excerpt["patterns"]),
        )
        print("    ", excerpt["source"])

    if item["match_count"] > len(excerpts):
        print(
            "  Additional matches retained in evidence:",
            item["match_count"] - len(excerpts),
        )

    summary.append({
        "path": item["path"],
        "sha256": item["sha256"],
        "score": item["score"],
        "match_count": item["match_count"],
        "matched_pattern_names":
            item["matched_pattern_names"],
        "ast_status": item["status"],
        "relevant_symbols": item["source_symbols"],
        "matching_lines": item["matches"],
    })

print()
print("PASS: ranked function/source references inventoried")
print("PASS: source file SHA-256 fingerprints recorded")


section("4. ASSESS WHAT THE SOURCE AUDIT ESTABLISHES")

relevant_files = {
    name: [
        item["path"]
        for item in matched
        if name in item.get("matched_pattern_names", [])
    ]
    for name in PATTERNS
}

for name, paths in relevant_files.items():
    print(name + ":")
    print("  Matched files:", len(paths))
    print("  Examples:", paths[:6])

print()
print("Static references to BDDL parsing: RECORDED")
print("Static references to region geometry: RECORDED")
print("Static references to site construction: RECORDED")
print("Static references to object placement: RECORDED")

print("Actual source-to-runtime call path: UNVERIFIED")
print("LIBERO version used to record episode: UNVERIFIED")
print("Original BDDL historical identity: UNVERIFIED")
print("Coordinate-frame equivalence: UNVERIFIED")
print("MuJoCo inherited defaults resolution: UNVERIFIED")
print("Compiled world-site positions: NOT COMPUTED")
print("Runtime BDDL region semantics: UNVERIFIED")
print("Original simulator reconstruction: UNVERIFIED")
print("Recorded initial-state restoration: UNVERIFIED")
print("SmolVLA/LIBERO integration: UNVERIFIED")
print("Live causal reasoning-action faithfulness: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("5. SAVE BLOCK 4F STRUCTURED EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "static_libero_region_source_path_inventory",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "STATIC_LIBERO_REGION_SOURCE_AUDIT_COMPLETED",
    "prior_block4e_verified": True,
    "bddl_sha256": BDDL_SHA256,
    "embedded_xml_sha256": XML_SHA256,
    "source_root": str(source_root),
    "python_files_scanned": len(candidate_files),
    "python_files_with_matches": len(matched),
    "selected_source_file_count": len(selected),
    "source_pattern_hit_counts": dict(pattern_counts),
    "source_pattern_file_inventory": relevant_files,
    "selected_source_evidence": summary,
    "skipped_or_unparsed_sources": [
        {
            "path": item["path"],
            "status": item["status"],
        }
        for item in results
        if item["status"] != "PARSED"
    ],
    "static_source_inventory_completed": True,
    "static_source_runtime_call_path_verified": False,
    "original_libero_source_identity_verified": False,
    "original_bddl_equivalence_verified": False,
    "bddl_xml_semantic_consistency_verified": False,
    "coordinate_frame_equivalence_verified": False,
    "mujoco_inherited_defaults_resolved": False,
    "compiled_site_world_positions_computed": False,
    "libero_region_runtime_semantics_verified": False,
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
    status() == {"?? " + SCRIPT, "?? " + OUTPUT},
    "Unexpected research artifact scope after audit",
)

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline changed",
)

print("PASS: Block 4F structured evidence saved")
print("PASS: exactly two new research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: no LIBERO, MuJoCo or pretrained model execution")
print("PASS: no demonstration observation/state/action values read")
print("PASS: no optimizer or training")
print("PASS: runtime source-path equivalence remains UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 4F SOURCE AUDIT COMPLETE")
