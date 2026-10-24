"""Day 39 Block 4I — coordinate-frame and offset provenance.

Static examination of:
- BDDL rectangle coordinate conversion
- tabletop workspace offset
- target-zone position and size expressions
- placement sampler reference and Z offsets
- rotation-related source references
- previously recorded BDDL/XML numerical correspondences

LIBERO source modules are never imported or executed.
The original HDF5 dataset is not opened.

No observations, states, init_state or expert actions read.
No simulator, policy, optimizer or training execution.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from math import isclose, isfinite
import ast
import json
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "66c8076"

SCRIPT = (
    "experiments/day39/"
    "04i_audit_coordinate_frame_offsets.py"
)
OUTPUT = (
    "outputs/day39/"
    "04i_coordinate_frame_offsets.json"
)

PRIOR_E = "outputs/day39/04e_region_geometry_provenance.json"
PRIOR_G = "outputs/day39/04g_tabletop_source_path.json"
PRIOR_H = "outputs/day39/04h_region_placement_logic.json"

TARGETS = {
    "envs/problems/libero_tabletop_manipulation.py": [
        "Libero_Tabletop_Manipulation.__init__",
        "Libero_Tabletop_Manipulation._load_sites_in_arena",
    ],
    "envs/bddl_base_domain.py": [
        "BDDLBaseDomain.__init__",
        "BDDLBaseDomain._add_placement_initializer",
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
    "envs/utils.py": [
        "rectangle2xyrange",
    ],
    "envs/bddl_utils.py": [
        "get_regions",
    ],
}

REFERENCE_TERMS = re.compile(
    r"workspace_offset|table_offset|z_offset|"
    r"reference_pos|base_offset|zone_centroid|"
    r"zone_size|site_pos|site_size|"
    r"x_ranges|y_ranges|rect_range|"
    r"rotation|yaw|quat|bottom_offset|"
    r"top_offset|object_[xyz]|"
    r"horizontal_radius|target_zone",
    flags=re.IGNORECASE,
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


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


def digest(data):
    return sha256(data).hexdigest()


def close(first, second):
    return (
        isfinite(first)
        and isfinite(second)
        and isclose(
            first,
            second,
            rel_tol=0.0,
            abs_tol=1e-10,
        )
    )


def locate_symbol(tree, qualified_name):
    node = tree

    for part in qualified_name.split("."):
        matching = [
            child
            for child in getattr(node, "body", [])
            if (
                isinstance(
                    child,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                        ast.ClassDef,
                    ),
                )
                and child.name == part
            )
        ]

        if len(matching) != 1:
            return None

        node = matching[0]

    return node


def call_name(call):
    return ast.unparse(call.func)


def inspect_symbol(node):
    """Inspect AST nodes only; never execute target code."""
    assignments = []
    calls = []
    branches = []

    for child in ast.walk(node):
        if isinstance(child, ast.Assign):
            expression = ast.unparse(child)

            if REFERENCE_TERMS.search(expression):
                assignments.append({
                    "line": child.lineno,
                    "expression": expression[:450],
                })

        elif isinstance(child, ast.AugAssign):
            expression = ast.unparse(child)

            if REFERENCE_TERMS.search(expression):
                assignments.append({
                    "line": child.lineno,
                    "expression": expression[:450],
                })

        elif isinstance(child, ast.Call):
            callee = call_name(child)

            arguments = {
                keyword.arg: ast.unparse(keyword.value)[:240]
                for keyword in child.keywords
                if keyword.arg is not None
            }

            if (
                REFERENCE_TERMS.search(callee)
                or any(
                    REFERENCE_TERMS.search(value)
                    for value in arguments.values()
                )
            ):
                calls.append({
                    "line": child.lineno,
                    "callee": callee[:180],
                    "keyword_arguments": arguments,
                    "positional_argument_count":
                        len(child.args),
                })

        elif isinstance(child, (ast.If, ast.While)):
            condition = ast.unparse(child.test)

            if REFERENCE_TERMS.search(condition):
                branches.append({
                    "line": child.lineno,
                    "kind": type(child).__name__,
                    "condition": condition[:350],
                })

    assignments.sort(key=lambda item: item["line"])
    calls.sort(key=lambda item: item["line"])
    branches.sort(key=lambda item: item["line"])

    return {
        "symbol_start_line": node.lineno,
        "symbol_end_line": getattr(
            node, "end_lineno", node.lineno
        ),
        "assignments": assignments[:100],
        "matching_call_references": calls[:100],
        "matching_branches": branches[:60],
        "assignment_truncated": len(assignments) > 100,
        "call_truncated": len(calls) > 100,
        "branch_truncated": len(branches) > 60,
        "implementation_executed": False,
    }


def find_assignment(node, target_name):
    matches = []

    for child in ast.walk(node):
        if not isinstance(child, ast.Assign):
            continue

        if any(
            ast.unparse(target) == target_name
            for target in child.targets
        ):
            matches.append(child)

    return matches


def find_call(node, terminal_name):
    return [
        child
        for child in ast.walk(node)
        if (
            isinstance(child, ast.Call)
            and call_name(child).split(".")[-1]
            == terminal_name
        )
    ]


def keyword_arguments(call):
    return {
        entry.arg: ast.unparse(entry.value)
        for entry in call.keywords
        if entry.arg is not None
    }


section("DAY 39 BLOCK 4I — COORDINATE-FRAME PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 4H closing commit",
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
    "Unexpected research-file scope: "
    + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4I evidence",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Run inside smolvla_local",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

e = json.loads(
    (ROOT / PRIOR_E).read_text(encoding="utf-8")
)
g = json.loads(
    (ROOT / PRIOR_G).read_text(encoding="utf-8")
)
h = json.loads(
    (ROOT / PRIOR_H).read_text(encoding="utf-8")
)

expected_statuses = (
    (
        e,
        "STATIC_REGION_GEOMETRY_PROVENANCE_AUDIT_COMPLETED",
    ),
    (
        g,
        "STATIC_TABLETOP_SOURCE_PATH_AUDIT_COMPLETED",
    ),
    (
        h,
        "STATIC_REGION_PLACEMENT_IMPLEMENTATION_AUDIT_COMPLETED",
    ),
)

for record, expected_status in expected_statuses:
    require(
        record["status"] == expected_status,
        "Previous research evidence incomplete",
    )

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

require(
    h["baseline_commit"] == "71b293a",
    "Block 4H baseline mismatch",
)
require(
    h["targeted_source_file_count"] == 6
    and h["targeted_function_count"] == 10,
    "Previous implementation audit incomplete",
)
require(
    e["bddl_region_count"] == 16
    and e["bddl_ranges_declared_count"] == 11,
    "Previous region inventory incomplete",
)

source_root = Path(h["source_root"]).resolve()

require(
    source_root.is_dir()
    and source_root.name == "libero"
    and source_root == Path(g["libero_source_root"]).resolve(),
    "LIBERO source root changed",
)

print("PASS: baseline 66c8076 verified")
print("PASS: Blocks 4E, 4G and 4H evidence verified")
print("PASS: previous scientific restrictions preserved")
print("PASS: exactly one untracked Block 4I script")
print("PASS: no simulation or policy execution")


section("1. VERIFY AND INSPECT SOURCE DEFINITIONS")

source_hashes = dict(g["source_sha256"])

rectangle_definitions = h[
    "rectangle2xyrange_discovery"
]["definitions"]

require(
    len(rectangle_definitions) == 1,
    "Rectangle converter discovery changed",
)

source_hashes["envs/utils.py"] = (
    rectangle_definitions[0]["source_sha256"]
)

results = {}
parsed_sources = {}

for relative, names in TARGETS.items():
    path = source_root / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(source_root),
        "Missing or unsafe local source: " + relative,
    )

    raw = path.read_bytes()

    require(
        len(raw) <= 1_000_000,
        "Unexpected large source: " + relative,
    )
    require(
        digest(raw) == source_hashes[relative],
        "LIBERO source fingerprint mismatch: " + relative,
    )

    tree = ast.parse(
        raw.decode("utf-8"),
        filename=relative,
    )

    parsed_sources[relative] = tree
    symbols = {}

    for name in names:
        node = locate_symbol(tree, name)

        require(
            node is not None,
            "Missing source symbol: " + name,
        )

        symbols[name] = inspect_symbol(node)

    results[relative] = {
        "sha256": digest(raw),
        "symbols": symbols,
    }

    print(
        "PASS:",
        relative,
        "| symbols:",
        len(symbols),
    )

print("PASS: seven targeted source files verified")
print("PASS: all definitions inspected without import")


section("2. VERIFY TABLETOP WORKSPACE-OFFSET SOURCE")

tabletop_tree = parsed_sources[
    "envs/problems/libero_tabletop_manipulation.py"
]

tabletop_init = locate_symbol(
    tabletop_tree,
    "Libero_Tabletop_Manipulation.__init__",
)

offset_assignments = find_assignment(
    tabletop_init,
    "self.table_offset",
)

require(
    len(offset_assignments) == 1,
    "Expected one tabletop-offset assignment",
)

literal_offset = ast.literal_eval(
    offset_assignments[0].value
)

require(
    tuple(literal_offset) == (0, 0, 0.90),
    "Tabletop offset changed",
)

workspace_update = [
    call
    for call in find_call(tabletop_init, "update")
    if (
        "workspace_offset" in ast.unparse(call)
        and "self.table_offset" in ast.unparse(call)
    )
]

require(
    bool(workspace_update),
    "Workspace offset forwarding not found",
)

z_offset_assignments = find_assignment(
    tabletop_init,
    "self.z_offset",
)

require(
    bool(z_offset_assignments),
    "Tabletop Z-offset expression missing",
)

z_offset_expressions = [
    ast.unparse(item.value)
    for item in z_offset_assignments
]

print("Tabletop offset literal:", literal_offset)
print("Workspace offset forwarded: YES")
print("Tabletop Z-offset expressions:", z_offset_expressions)

print("PASS: source-defined tabletop offset recorded")
print("PASS: workspace-offset forwarding reference found")
print("LIMITATION: no runtime world-frame transform computed")


section("3. VERIFY TARGET-ZONE CENTRE AND SIZE EXPRESSIONS")

target_tree = parsed_sources[
    "envs/objects/target_zones.py"
]

target_init = locate_symbol(
    target_tree,
    "TargetZone.__init__",
)

position_assignments = find_assignment(
    target_init,
    "self.pos",
)

size_assignments = find_assignment(
    target_init,
    "self.size",
)

require(
    len(position_assignments) == 1,
    "Expected one target-zone position assignment",
)
require(
    len(size_assignments) == 1,
    "Expected one target-zone size assignment",
)

position_expression = ast.unparse(
    position_assignments[0].value
)
size_expression = ast.unparse(
    size_assignments[0].value
)

require(
    "zone_centroid_xy" in position_expression
    and "z_offset" in position_expression,
    "Unexpected target-zone position expression",
)

require(
    "zone_size" in size_expression
    and "zone_height" in size_expression,
    "Unexpected target-zone size expression",
)

tabletop_sites = locate_symbol(
    tabletop_tree,
    "Libero_Tabletop_Manipulation._load_sites_in_arena",
)

zone_calls = find_call(
    tabletop_sites,
    "TargetZone",
)

require(
    bool(zone_calls),
    "Expected TargetZone construction reference",
)

zone_keywords = [
    keyword_arguments(call)
    for call in zone_calls
]

require(
    any(
        "zone_centroid_xy" in arguments
        and "zone_size" in arguments
        for arguments in zone_keywords
    ),
    "Target-zone argument forwarding missing",
)

print("Target-zone position:", position_expression)
print("Target-zone size:", size_expression)
print("TargetZone construction calls:", len(zone_calls))

print("PASS: site-centre construction expression verified")
print("PASS: site-size construction expression verified")
print("LIMITATION: no TargetZone instance constructed")


section("4. INVENTORY PLACEMENT OFFSET AND ROTATION SOURCES")

domain_tree = parsed_sources[
    "envs/bddl_base_domain.py"
]
sampler_tree = parsed_sources[
    "envs/regions/base_region_sampler.py"
]
workspace_tree = parsed_sources[
    "envs/regions/workspace_region_sampler.py"
]

placement = locate_symbol(
    domain_tree,
    "BDDLBaseDomain._add_placement_initializer",
)
sampler = locate_symbol(
    sampler_tree,
    "MultiRegionRandomSampler.sample",
)
sampler_init = locate_symbol(
    sampler_tree,
    "MultiRegionRandomSampler.__init__",
)
rotation = locate_symbol(
    workspace_tree,
    "TableRegionSampler._sample_quat",
)

placement_calls = []

for child in ast.walk(placement):
    if not isinstance(child, ast.Call):
        continue

    callee = call_name(child)

    if any(
        term in callee
        for term in (
            "rectangle2xyrange",
            "MultiRegionRandomSampler",
            "get_region_samplers",
            "SiteRegionRandomSampler",
            "ObjectBasedSampler",
            "InSiteRegionRandomSampler",
        )
    ):
        placement_calls.append({
            "line": child.lineno,
            "callee": callee,
            "keyword_arguments": keyword_arguments(child),
        })

sampler_assignments = [
    {
        "line": item.lineno,
        "expression": ast.unparse(item)[:350],
    }
    for item in ast.walk(sampler)
    if isinstance(
        item,
        (ast.Assign, ast.AugAssign),
    )
    and REFERENCE_TERMS.search(ast.unparse(item))
]

sampler_init_assignments = [
    ast.unparse(item)
    for item in ast.walk(sampler_init)
    if isinstance(item, ast.Assign)
    and REFERENCE_TERMS.search(ast.unparse(item))
]

rotation_statements = [
    {
        "line": item.lineno,
        "expression": ast.unparse(item)[:300],
    }
    for item in ast.walk(rotation)
    if isinstance(
        item,
        (ast.Assign, ast.Return, ast.If),
    )
    and REFERENCE_TERMS.search(ast.unparse(item))
]

require(
    any(
        "rectangle2xyrange" in item["callee"]
        for item in placement_calls
    ),
    "Rectangle conversion reference missing",
)

require(
    any(
        "MultiRegionRandomSampler" in item["callee"]
        for item in placement_calls
    ),
    "Placement sampler reference missing",
)

require(
    any(
        "base_offset" in item["expression"]
        for item in sampler_assignments
    ),
    "Sampler base offset references missing",
)

require(
    any(
        "object_z" in item["expression"]
        for item in sampler_assignments
    ),
    "Sampler object Z-offset references missing",
)

print("Placement-related calls:", len(placement_calls))

for item in placement_calls:
    print(
        "  L" + str(item["line"]),
        item["callee"],
    )

print(
    "Sampler offset-related assignments:",
    len(sampler_assignments),
)
print(
    "Sampler initialization references:",
    len(sampler_init_assignments),
)
print(
    "Rotation-related statements:",
    len(rotation_statements),
)

print("PASS: placement conversion references identified")
print("PASS: reference-position expressions inventoried")
print("PASS: object-Z calculation expressions inventoried")
print("PASS: rotation-handling expressions inventoried")
print("LIMITATION: no placement branch or sampler executed")


section("5. RECHECK RECORDED BDDL/XML NUMERICAL EVIDENCE")

regions = e["region_geometry_results"]

require(
    len(regions) == 16,
    "Unexpected previous region evidence count",
)

numeric_matches = 0
max_xy_centre_difference = 0.0
max_xy_size_difference = 0.0

table_site_ancestry = {}
fixture_site_ancestry = {}

for name, result in sorted(regions.items()):
    bddl = result["bddl"]
    site_records = result["xml_site_comparisons"]

    require(
        len(site_records) == 1,
        "Unexpected XML site record: " + name,
    )

    site = site_records[0]["xml_site"]
    ancestry = site["body_ancestry"]

    require(
        isinstance(ancestry, list),
        "Invalid XML ancestry record",
    )

    if bddl["ranges_declared"]:
        rectangles = bddl["range_rectangles"]

        require(
            len(rectangles) == 1,
            "Expected one BDDL rectangle: " + name,
        )

        centre = rectangles[0][
            "arithmetic_center_xy"
        ]
        half_extents = rectangles[0][
            "arithmetic_half_extents_xy"
        ]

        position = site["attributes"]["pos"]["numbers"]
        size = site["attributes"]["size"]["numbers"]

        require(
            position is not None
            and size is not None
            and len(position) == 3
            and len(size) == 3,
            "Missing recorded XML site geometry",
        )

        require(
            result["target"] == "main_table",
            "Unexpected rectangle target: " + name,
        )

        for axis in (0, 1):
            centre_error = abs(
                centre[axis] - position[axis]
            )
            size_error = abs(
                half_extents[axis] - size[axis]
            )

            max_xy_centre_difference = max(
                max_xy_centre_difference,
                centre_error,
            )

            max_xy_size_difference = max(
                max_xy_size_difference,
                size_error,
            )

            require(
                close(centre[axis], position[axis]),
                "Raw XY centre mismatch: " + name,
            )

            require(
                close(half_extents[axis], size[axis]),
                "Raw XY half-extent mismatch: " + name,
            )

        table_site_ancestry[name] = ancestry
        numeric_matches += 1

    else:
        fixture_site_ancestry[name] = {
            "target": result["target"],
            "body_ancestry": ancestry,
        }

require(
    numeric_matches == 11,
    "Expected eleven arithmetic correspondences",
)
require(
    len(fixture_site_ancestry) == 5,
    "Expected five fixture-defined regions",
)

print("BDDL/XML raw XY matches:", numeric_matches, "/ 11")
print(
    "Maximum XY centre difference:",
    max_xy_centre_difference,
)
print(
    "Maximum XY half-extent difference:",
    max_xy_size_difference,
)

print("Rectangle-region ancestry:")
for name, ancestry in table_site_ancestry.items():
    print(" ", name, "=>", ancestry)

print("Fixture-defined region ancestry:")
for name, entry in fixture_site_ancestry.items():
    print(
        " ",
        name,
        "=>",
        entry["target"],
        entry["body_ancestry"],
    )

print("PASS: numerical agreement preserved")
print("PASS: fixture region ancestry recorded")
print("LIMITATION: XML local and world frames not equated")


section("6. CREATE STATIC REFERENCE-FRAME LEDGER")

ledger = [
    {
        "stage": "bddl_rectangle",
        "evidence": "Eleven explicit BDDL XY rectangles",
        "reference_frame": "UNVERIFIED",
        "runtime_transform_verified": False,
    },
    {
        "stage": "rectangle_conversion",
        "evidence": (
            "Local rectangle2xyrange implementation "
            "separates X and Y bounds"
        ),
        "reference_frame": "INPUT_FRAME_UNVERIFIED",
        "runtime_transform_verified": False,
    },
    {
        "stage": "tabletop_target_zone",
        "evidence": (
            "Target-zone positions use region XY centres "
            "with a source-defined Z offset"
        ),
        "reference_frame": "SITE_LOCAL_FRAME_UNVERIFIED",
        "runtime_transform_verified": False,
    },
    {
        "stage": "tabletop_workspace",
        "evidence": (
            "Local tabletop constructor declares "
            "table_offset=(0,0,0.90)"
        ),
        "reference_frame": "RUNTIME_WORLD_MAPPING_UNVERIFIED",
        "runtime_transform_verified": False,
    },
    {
        "stage": "sampler_reference_position",
        "evidence": (
            "Sampling source uses reference_pos, "
            "base_offset and optional reference objects"
        ),
        "reference_frame": "RUNTIME_REFERENCE_UNVERIFIED",
        "runtime_transform_verified": False,
    },
    {
        "stage": "sampler_vertical_placement",
        "evidence": (
            "Sampling source includes z_offset and "
            "object bottom/top offsets"
        ),
        "reference_frame": "RUNTIME_Z_COORDINATES_UNVERIFIED",
        "runtime_transform_verified": False,
    },
    {
        "stage": "sampler_orientation",
        "evidence": (
            "Sampling source includes yaw/rotation "
            "and quaternion operations"
        ),
        "reference_frame": "RUNTIME_ORIENTATION_UNVERIFIED",
        "runtime_transform_verified": False,
    },
]

for entry in ledger:
    print(
        entry["stage"],
        "=>",
        entry["reference_frame"],
    )

print("PASS: seven-stage reference-frame ledger recorded")
print("LIMITATION: no coordinate-frame parity established")


section("7. PRESERVE SCIENTIFIC AND SECURITY RESTRICTIONS")

require(
    g["dynamic_evaluation_reference_count"] == 2,
    "Dynamic-evaluation inventory changed",
)

print("Dynamic evaluation references: 2 RECORDED")
print("Dynamic evaluation: NOT EXECUTED")
print("Input trust and exploitability: NOT VERIFIED")
print("Original LIBERO source identity: UNVERIFIED")
print("Original task equivalence: UNVERIFIED")
print("BDDL/XML coordinate-frame parity: UNVERIFIED")
print("Compiled MuJoCo world pose: NOT COMPUTED")
print("Runtime placement sampling: NOT EXECUTED")
print("Historical simulator reconstruction: UNVERIFIED")
print("Recorded initial-state restoration: UNVERIFIED")
print("Runtime controller compatibility: UNVERIFIED")
print("Integrated SmolVLA/LIBERO: UNVERIFIED")
print("Real causal faithfulness: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("8. SAVE STRUCTURED BLOCK 4I EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "static_coordinate_frame_offset_provenance",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "STATIC_COORDINATE_FRAME_OFFSET_AUDIT_COMPLETED",
    "prior_block4h_verified": True,
    "source_root": str(source_root),
    "targeted_source_file_count": len(TARGETS),
    "source_results": results,
    "tabletop_offset_literal": list(literal_offset),
    "tabletop_z_offset_expressions": z_offset_expressions,
    "workspace_offset_forwarding_reference_found": True,
    "target_zone_position_expression": position_expression,
    "target_zone_size_expression": size_expression,
    "target_zone_keyword_call_inventory": zone_keywords,
    "placement_call_references": placement_calls,
    "sampler_offset_assignments": sampler_assignments,
    "sampler_init_offset_assignments":
        sampler_init_assignments,
    "sampler_rotation_statements": rotation_statements,
    "previous_numeric_xy_correspondence_count":
        numeric_matches,
    "maximum_raw_xy_centre_difference":
        max_xy_centre_difference,
    "maximum_raw_xy_half_extent_difference":
        max_xy_size_difference,
    "rectangle_region_xml_body_ancestry":
        table_site_ancestry,
    "fixture_region_xml_body_ancestry":
        fixture_site_ancestry,
    "static_reference_frame_ledger": ledger,
    "static_reference_frame_ledger_completed": True,
    "source_fingerprints_verified": True,
    "historical_libero_source_identity_verified": False,
    "original_bddl_equivalence_verified": False,
    "bddl_xml_semantic_consistency_verified": False,
    "coordinate_frame_equivalence_verified": False,
    "runtime_placement_offsets_verified": False,
    "runtime_initialization_parity_verified": False,
    "compiled_site_world_positions_computed": False,
    "mujoco_inherited_defaults_resolved": False,
    "libero_region_runtime_semantics_verified": False,
    "runtime_controller_compatibility_verified": False,
    "live_causal_reasoning_action_faithfulness_verified": False,
    "integrated_runtime_compatibility_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "dynamic_evaluation_executed": False,
    "dynamic_evaluation_input_safety_verified": False,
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
    "Unexpected research-artifact scope",
)

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline unexpectedly changed",
)

print("PASS: Block 4I evidence saved")
print("PASS: exactly two untracked research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: no HDF5 opened")
print("PASS: no LIBERO or MuJoCo runtime executed")
print("PASS: no policy inference or robot actions")
print("PASS: no optimizer or training")
print("PASS: coordinate-frame equivalence UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: commit and push deferred for review")

section("DAY 39 BLOCK 4I STATIC OFFSET AUDIT COMPLETE")
