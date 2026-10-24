"""Day 39 Block 4E — static BDDL region geometry provenance.

Inspect BDDL region coordinate ranges, yaw declarations,
and corresponding embedded XML site attributes and ancestry.

Numerical comparisons are descriptive only. Site-local and
BDDL region coordinate frames are NOT established as equal.

No simulator, policy inference, demonstration values,
action execution, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from math import hypot, isfinite
import ast
import json
import subprocess
import sys
import xml.etree.ElementTree as ET

import h5py


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "3317535"

SCRIPT = (
    "experiments/day39/"
    "04e_audit_region_geometry_provenance.py"
)
OUTPUT = (
    "outputs/day39/"
    "04e_region_geometry_provenance.json"
)

A = "outputs/day39/04a_bddl_task_provenance.json"
B = "outputs/day39/04b_bddl_xml_structure.json"
C = "outputs/day39/04c_regions_object_naming.json"
D = "outputs/day39/04d_instance_region_correspondence.json"

BDDL_HASH = (
    "9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b"
)
XML_HASH = (
    "1442a29d61f2ab2ea6045406d44544ba5899223bb81902a3fa01a28e7edb8846"
)

NUMERIC_SITE_ATTRIBUTES = (
    "pos", "size", "quat", "euler", "axisangle",
    "xyaxes", "fromto",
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


def tokenize(source):
    tokens = []
    i = 0

    while i < len(source):
        ch = source[i]

        if ch.isspace():
            i += 1
            continue

        if ch == ";":
            end = source.find("\n", i)
            i = len(source) if end < 0 else end + 1
            continue

        if ch in "()":
            tokens.append(ch)
            i += 1
            continue

        if ch == '"':
            start = i
            i += 1
            escaped = False

            while i < len(source):
                current = source[i]
                i += 1

                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    break
            else:
                raise ValueError("Unterminated BDDL string")

            tokens.append(source[start:i])
            continue

        start = i

        while (
            i < len(source)
            and not source[i].isspace()
            and source[i] not in "();"
        ):
            i += 1

        require(i > start, "Invalid BDDL token")
        tokens.append(source[start:i])

    return tokens


def parse(tokens):
    offset = 0

    def expression(depth=0):
        nonlocal offset

        require(depth < 100, "Excessive BDDL nesting")
        require(offset < len(tokens), "Unexpected end of BDDL")

        token = tokens[offset]
        offset += 1

        require(token != ")", "Unexpected closing parenthesis")

        if token != "(":
            return token

        result = []

        while offset < len(tokens):
            if tokens[offset] == ")":
                offset += 1
                return result

            result.append(expression(depth + 1))

        raise ValueError("Unclosed BDDL expression")

    roots = []

    while offset < len(tokens):
        roots.append(expression())

    return roots


def flatten(node):
    if isinstance(node, str):
        return [node]

    if isinstance(node, list):
        result = []

        for child in node:
            result.extend(flatten(child))

        return result

    return []


def numeric_groups(node, width):
    """Collect explicit numeric leaf groups, without interpretation."""
    result = []

    def visit(value):
        if not isinstance(value, list):
            return

        if len(value) == width and all(
            isinstance(part, str) for part in value
        ):
            try:
                numbers = [float(part) for part in value]
            except ValueError:
                numbers = None

            if (
                numbers is not None
                and all(isfinite(number) for number in numbers)
            ):
                result.append(numbers)
                return

        for child in value:
            visit(child)

    visit(node)
    return result


def numeric_attribute(element, attribute):
    raw = element.get(attribute)

    if raw is None:
        return {
            "present": False,
            "raw": None,
            "numbers": None,
            "parseable": False,
        }

    try:
        numbers = [float(item) for item in raw.split()]
        valid = bool(numbers) and all(
            isfinite(number) for number in numbers
        )
    except ValueError:
        numbers = None
        valid = False

    return {
        "present": True,
        "raw": raw,
        "numbers": numbers if valid else None,
        "parseable": valid,
    }


def extract_xml_sites(xml_root):
    """Keep site names, attributes and named body ancestry."""
    sites = {}

    def visit(node, ancestor_bodies):
        bodies = list(ancestor_bodies)

        if node.tag == "body":
            body_name = node.get("name")

            if body_name:
                bodies.append(body_name)

        if node.tag == "site" and node.get("name"):
            name = node.get("name")

            sites.setdefault(name, []).append({
                "body_ancestry": bodies,
                "attributes": {
                    attribute: numeric_attribute(node, attribute)
                    for attribute in NUMERIC_SITE_ATTRIBUTES
                },
                "site_type": node.get("type"),
                "site_class": node.get("class"),
                "site_group": node.get("group"),
                "parent_element_tag": None,
                "xml_site_semantics_verified": False,
            })

        for child in node:
            visit(child, bodies)

    visit(xml_root, [])
    return sites


section("DAY 39 BLOCK 4E — GEOMETRY PROVENANCE PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 4D closing commit",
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
    "Unexpected research artifact scope: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Run inside smolvla_local",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

a = json.loads((ROOT / A).read_text(encoding="utf-8"))
b = json.loads((ROOT / B).read_text(encoding="utf-8"))
c = json.loads((ROOT / C).read_text(encoding="utf-8"))
d = json.loads((ROOT / D).read_text(encoding="utf-8"))

expected_statuses = (
    (a, "STATIC_BDDL_TASK_PROVENANCE_AUDIT_COMPLETED"),
    (b, "STATIC_BDDL_XML_STRUCTURE_AUDIT_COMPLETED"),
    (c, "STATIC_BDDL_REGIONS_NAMING_AUDIT_COMPLETED"),
    (d, "STATIC_INSTANCE_REGION_CORRESPONDENCE_AUDIT_COMPLETED"),
)

for record, expected in expected_statuses:
    require(
        record["status"] == expected,
        "Previous research evidence incomplete",
    )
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
        "Research gate unexpectedly promoted",
    )

require(
    d["baseline_commit"] == "49c0570",
    "Previous evidence baseline mismatch",
)
require(
    d["region_exact_site_matches"] == 16
    and d["region_expected_sites_missing"] == 0,
    "Block 4D exact site inventory incomplete",
)

bddl_path = Path(b["bddl_path"])
dataset_path = Path(a["original_dataset"]["path"])

require(
    bddl_path.is_file() and dataset_path.is_file(),
    "Original sources not found",
)

raw_bddl = bddl_path.read_bytes()

require(
    digest(raw_bddl) ==
    BDDL_HASH ==
    b["bddl_sha256"] ==
    c["bddl_sha256"] ==
    d["bddl_sha256"],
    "BDDL provenance fingerprint mismatch",
)

print("PASS: Block 4D closing commit verified")
print("PASS: Blocks 4A–4D evidence checked")
print("PASS: local BDDL fingerprint unchanged")
print("PASS: exact untracked artifact scope")
print("PASS: scientific restrictions preserved")


section("1. PARSE BDDL NUMERICAL REGION DECLARATIONS")

tokens = tokenize(raw_bddl.decode("utf-8"))
roots = parse(tokens)

require(
    len(roots) == 1
    and isinstance(roots[0], list)
    and roots[0][0].casefold() == "define",
    "Unexpected BDDL root",
)
require(
    len(tokens) == b["bddl_token_count"],
    "BDDL token count changed",
)

region_sections = [
    child
    for child in roots[0][1:]
    if (
        isinstance(child, list)
        and child
        and isinstance(child[0], str)
        and child[0].casefold() == ":regions"
    )
]

require(
    len(region_sections) == 1,
    "Expected exactly one BDDL regions section",
)

regions = {}

for entry in region_sections[0][1:]:
    require(
        isinstance(entry, list)
        and entry
        and isinstance(entry[0], str),
        "Malformed BDDL region declaration",
    )

    name = entry[0]

    require(name not in regions, "Duplicate BDDL region")

    fields = {}

    for field in entry[1:]:
        if (
            isinstance(field, list)
            and field
            and isinstance(field[0], str)
        ):
            fields.setdefault(
                field[0].casefold(), []
            ).append(field[1:])

    targets = [
        flatten(value)
        for value in fields.get(":target", [])
    ]

    target = (
        targets[0][0]
        if len(targets) == 1 and len(targets[0]) == 1
        else None
    )

    ranges = [
        rectangle
        for expression in fields.get(":ranges", [])
        for rectangle in numeric_groups(expression, 4)
    ]

    yaws = [
        pair
        for expression in fields.get(":yaw_rotation", [])
        for pair in numeric_groups(expression, 2)
    ]

    rectangles = []

    for values in ranges:
        x0, y0, x1, y1 = values

        rectangles.append({
            "raw": values,
            "lower_le_upper": x0 <= x1 and y0 <= y1,
            "arithmetic_center_xy": [
                (x0 + x1) / 2,
                (y0 + y1) / 2,
            ],
            "arithmetic_half_extents_xy": [
                abs(x1 - x0) / 2,
                abs(y1 - y0) / 2,
            ],
            "coordinate_frame_verified": False,
        })

    regions[name] = {
        "target": target,
        "field_names": sorted(fields),
        "ranges_declared": ":ranges" in fields,
        "range_rectangles": rectangles,
        "yaw_rotation_declared": ":yaw_rotation" in fields,
        "yaw_numeric_pairs": yaws,
        "region_coordinate_frame_verified": False,
    }

require(
    len(regions) == 16
    and set(regions) == set(d["region_site_correspondence_results"]),
    "BDDL region inventory changed",
)

range_declared = sum(
    item["ranges_declared"] for item in regions.values()
)
target_only = sum(
    not item["ranges_declared"] for item in regions.values()
)
yaw_declared = sum(
    item["yaw_rotation_declared"] for item in regions.values()
)

print("PASS: sixteen region definitions identified")
print("Regions declaring :ranges:", range_declared)
print("Regions without :ranges:", target_only)
print("Regions declaring :yaw_rotation:", yaw_declared)

for name, item in regions.items():
    print(
        "BDDL REGION:", name,
        "| target:", item["target"],
        "| rectangles:", len(item["range_rectangles"]),
        "| yaw pairs:", len(item["yaw_numeric_pairs"]),
    )


section("2. READ RECORDED XML METADATA ATTRIBUTE ONLY")

with h5py.File(dataset_path, "r") as handle:
    demo = handle["data/demo_0"]

    require(
        "model_file" in demo.attrs,
        "Recorded embedded XML metadata missing",
    )

    raw_value = demo.attrs["model_file"]

    require(
        isinstance(raw_value, (str, bytes)),
        "Unexpected embedded XML attribute type",
    )

    raw_xml = (
        raw_value.encode("utf-8")
        if isinstance(raw_value, str)
        else bytes(raw_value)
    )

require(
    digest(raw_xml) ==
    XML_HASH ==
    c["embedded_xml_sha256"] ==
    d["embedded_xml_sha256"],
    "Embedded XML fingerprint mismatch",
)

xml_root = ET.fromstring(raw_xml)
xml_sites = extract_xml_sites(xml_root)

print("PASS: original embedded XML fingerprint unchanged")
print("Distinct named XML sites:", len(xml_sites))
print("PASS: XML parsed statically without simulator")
print("PASS: no demonstration action/state values read")


section("3. COMPARE REGION AND SITE ATTRIBUTES")

results = {}
sites_found = 0
sites_with_position = 0
sites_without_position = 0
ambiguous_site_names = 0

for name, region in regions.items():
    expected = d["region_site_correspondence_results"][name][
        "expected_site_name"
    ]

    require(
        expected == f"{region['target']}_{name}",
        "Target-qualified site naming changed: " + name,
    )

    matches = xml_sites.get(expected, [])

    require(
        bool(matches),
        "Previously identified site missing: " + expected,
    )

    sites_found += 1

    if len(matches) != 1:
        ambiguous_site_names += 1

    comparisons = []

    for site in matches:
        position = site["attributes"]["pos"]
        size = site["attributes"]["size"]

        xy_checks = []

        if (
            position["parseable"]
            and len(position["numbers"]) == 3
        ):
            sites_with_position += 1

            x, y, _ = position["numbers"]

            for rectangle in region["range_rectangles"]:
                center = rectangle["arithmetic_center_xy"]

                xy_checks.append({
                    "bddl_rectangle_center_xy": center,
                    "xml_site_local_position_xy": [x, y],
                    "raw_xy_arithmetic_distance": hypot(
                        x - center[0],
                        y - center[1],
                    ),
                    "same_coordinate_frame_verified": False,
                    "geometric_equivalence_verified": False,
                })
        else:
            sites_without_position += 1

        comparisons.append({
            "xml_site": site,
            "site_explicit_position_available":
                position["parseable"]
                and len(position["numbers"] or []) == 3,
            "site_explicit_size_available": size["parseable"],
            "raw_xy_comparisons": xy_checks,
            "site_world_pose_computed": False,
            "mujoco_default_attributes_resolved": False,
            "target_coordinate_transforms_applied": False,
        })

    results[name] = {
        "target": region["target"],
        "expected_site_name": expected,
        "matching_site_element_count": len(matches),
        "bddl": region,
        "xml_site_comparisons": comparisons,
        "numeric_correspondence_only": True,
        "region_geometry_equivalence_verified": False,
        "runtime_region_semantics_verified": False,
    }

    sample_site = matches[0]

    print("REGION:", name)
    print("  Target:", region["target"])
    print("  XML site:", expected)
    print("  Site ancestry:", sample_site["body_ancestry"])
    print("  Site pos:", sample_site["attributes"]["pos"]["raw"])
    print("  Site size:", sample_site["attributes"]["size"]["raw"])
    print("  Site type:", sample_site["site_type"])
    print("  BDDL rectangles:", [
        item["raw"] for item in region["range_rectangles"]
    ])
    print("  BDDL yaw intervals:", region["yaw_numeric_pairs"])

    if comparisons[0]["raw_xy_comparisons"]:
        print(
            "  Arithmetic xy distances:",
            [
                item["raw_xy_arithmetic_distance"]
                for item in comparisons[0]["raw_xy_comparisons"]
            ],
        )

require(sites_found == 16, "Expected sixteen matched sites")

print("PASS: all sixteen region-site records inspected")
print("Region-site elements with explicit xyz:", sites_with_position)
print("Region-site elements lacking explicit xyz:",
      sites_without_position)
print("Region names with multiple site elements:",
      ambiguous_site_names)


section("4. IDENTIFY COORDINATE-FRAME LIMITATIONS")

print("BDDL rectangular coordinates: RECORDED")
print("BDDL yaw declarations: RECORDED")
print("XML site position/size/type attributes: RECORDED")
print("XML named body ancestry: RECORDED")

print("Coordinate frame equivalence: UNVERIFIED")
print("Site world-space geometry: NOT COMPUTED")
print("MuJoCo inherited defaults: NOT RESOLVED")
print("LIBERO region construction semantics: UNVERIFIED")
print("BDDL/XML geometric equivalence: UNVERIFIED")
print("Historical BDDL task identity: UNVERIFIED")
print("Recorded simulator restoration: UNVERIFIED")
print("Real causal faithfulness: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("5. SAVE STRUCTURED BLOCK 4E EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "static_bddl_region_xml_coordinate_provenance",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "STATIC_REGION_GEOMETRY_PROVENANCE_AUDIT_COMPLETED",
    "prior_block4d_verified": True,
    "bddl_sha256": digest(raw_bddl),
    "embedded_xml_sha256": digest(raw_xml),
    "bddl_region_count": len(regions),
    "bddl_ranges_declared_count": range_declared,
    "bddl_without_ranges_count": target_only,
    "bddl_yaw_rotation_declared_count": yaw_declared,
    "region_geometry_results": results,
    "xml_region_site_name_matches": sites_found,
    "xml_sites_with_explicit_position": sites_with_position,
    "xml_sites_without_explicit_position":
        sites_without_position,
    "region_names_with_duplicate_site_elements":
        ambiguous_site_names,
    "all_previous_region_site_names_found": True,
    "numeric_values_are_descriptive_only": True,
    "coordinate_frame_equivalence_verified": False,
    "site_world_pose_computed": False,
    "mujoco_inherited_defaults_resolved": False,
    "libero_region_construction_semantics_verified": False,
    "bddl_region_geometry_equivalence_verified": False,
    "dataset_bddl_identity_verified": False,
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
    "Unexpected research artifacts after audit",
)
require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline changed",
)

print("PASS: Block 4E evidence saved")
print("PASS: exactly two untracked research artifacts")
print("PASS: previous committed files unchanged")
print("PASS: no demonstration observation/state/action values read")
print("PASS: no simulator/model/optimizer/training execution")
print("PASS: all geometric equivalence claims UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 4E GEOMETRY AUDIT COMPLETE")
