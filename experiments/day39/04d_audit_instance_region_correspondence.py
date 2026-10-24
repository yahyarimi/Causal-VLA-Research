"""Day 39 Block 4D — static instance and region-site correspondence.

Read only the verified local BDDL and the embedded HDF5 XML
metadata attribute. Compare complete object-instance names
and target-qualified region-site names.

No demonstration observations, states, init_state, actions,
simulation, policy inference, optimizer or training.
"""

from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import h5py


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "49c0570"

SCRIPT = (
    "experiments/day39/"
    "04d_audit_instance_region_correspondence.py"
)
OUTPUT = (
    "outputs/day39/"
    "04d_instance_region_correspondence.json"
)

PRIOR_C = "outputs/day39/04c_regions_object_naming.json"
PRIOR_B = "outputs/day39/04b_bddl_xml_structure.json"
PRIOR_A = "outputs/day39/04a_bddl_task_provenance.json"

EXPECTED_BDDL_HASH = (
    "9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b"
)
EXPECTED_XML_HASH = (
    "1442a29d61f2ab2ea6045406d44544ba5899223bb81902a3fa01a28e7edb8846"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


def digest(data):
    return sha256(data).hexdigest()


def status():
    return set(
        git(
            "status", "--porcelain", "--untracked-files=all"
        ).splitlines()
    )


def tokenize(text):
    result = []
    i = 0

    while i < len(text):
        char = text[i]

        if char.isspace():
            i += 1
            continue

        if char == ";":
            end = text.find("\n", i)
            i = len(text) if end < 0 else end + 1
            continue

        if char in "()":
            result.append(char)
            i += 1
            continue

        if char == '"':
            start = i
            i += 1
            escaped = False

            while i < len(text):
                current = text[i]
                i += 1

                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    break
            else:
                raise ValueError("Unterminated BDDL string")

            result.append(text[start:i])
            continue

        start = i

        while (
            i < len(text)
            and not text[i].isspace()
            and text[i] not in "();"
        ):
            i += 1

        require(i > start, "Unexpected BDDL token")
        result.append(text[start:i])

    return result


def parse(tokens):
    index = 0

    def expression(depth=0):
        nonlocal index

        require(depth < 100, "Excessive BDDL nesting")
        require(index < len(tokens), "Unexpected BDDL ending")

        token = tokens[index]
        index += 1

        require(token != ")", "Unexpected closing parenthesis")

        if token != "(":
            return token

        children = []

        while index < len(tokens):
            if tokens[index] == ")":
                index += 1
                return children

            children.append(expression(depth + 1))

        raise ValueError("Unclosed BDDL expression")

    roots = []

    while index < len(tokens):
        roots.append(expression())

    return roots


def flatten_atoms(node):
    if isinstance(node, str):
        return [node]

    if isinstance(node, list):
        result = []

        for child in node:
            result.extend(flatten_atoms(child))

        return result

    return []


def exact_instance_relation(name, instance):
    """Require the full instance name and a token boundary."""
    return (
        name == instance
        or name.startswith(instance + "_")
    )


def synthetic_matching_tests():
    cases = {
        "bowl_1_main_matches_bowl_1": (
            "akita_black_bowl_1_main",
            "akita_black_bowl_1",
            True,
        ),
        "bowl_1_main_not_bowl_2": (
            "akita_black_bowl_1_main",
            "akita_black_bowl_2",
            False,
        ),
        "bowl_2_main_not_bowl_1": (
            "akita_black_bowl_2_main",
            "akita_black_bowl_1",
            False,
        ),
        "bowl_12_not_bowl_1": (
            "akita_black_bowl_12_main",
            "akita_black_bowl_1",
            False,
        ),
        "plate_region_not_plate_instance": (
            "main_table_plate_region",
            "plate_1",
            False,
        ),
        "plate_main_matches_plate_instance": (
            "plate_1_main",
            "plate_1",
            True,
        ),
        "unrelated_prefix_not_accepted": (
            "other_plate_1_main",
            "plate_1",
            False,
        ),
        "cabinet_region_matches_cabinet_prefix": (
            "wooden_cabinet_1_top_region",
            "wooden_cabinet_1",
            True,
        ),
    }

    verified = {}

    for name, (element, instance, expected) in cases.items():
        actual = exact_instance_relation(element, instance)

        require(
            actual is expected,
            "Synthetic boundary check failed: " + name,
        )

        verified[name] = {
            "passed": True,
            "expected_match": expected,
        }

    return verified


section("DAY 39 BLOCK 4D — INSTANCE CORRESPONDENCE PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected closing commit",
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
    "Unexpected artifact scope: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4D evidence",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Run in smolvla_local",
)

a = json.loads((ROOT / PRIOR_A).read_text(encoding="utf-8"))
b = json.loads((ROOT / PRIOR_B).read_text(encoding="utf-8"))
c = json.loads((ROOT / PRIOR_C).read_text(encoding="utf-8"))

require(
    a["status"] ==
    "STATIC_BDDL_TASK_PROVENANCE_AUDIT_COMPLETED",
    "Block 4A evidence incomplete",
)
require(
    b["status"] ==
    "STATIC_BDDL_XML_STRUCTURE_AUDIT_COMPLETED",
    "Block 4B evidence incomplete",
)
require(
    c["status"] ==
    "STATIC_BDDL_REGIONS_NAMING_AUDIT_COMPLETED",
    "Block 4C evidence incomplete",
)
require(
    c["baseline_commit"] == "6bf7f42",
    "Block 4C evidence baseline mismatch",
)

for record in (a, b, c):
    require(
        record["optimizer_steps"] == 0
        and record["training_readiness"] is False
        and record["live_rollout_authorized"] is False
        and record["adapter_conditioning_authorized"] is False,
        "Scientific restrictions changed",
    )
    require(
        all(
            record["gates"][key] == "UNVERIFIED"
            for key in ("G5", "G6", "G7")
        ),
        "Research gate unexpectedly promoted",
    )

bddl_path = Path(b["bddl_path"])
dataset_path = Path(a["original_dataset"]["path"])

require(
    bddl_path.is_file() and dataset_path.is_file(),
    "Original source files missing",
)

raw_bddl = bddl_path.read_bytes()

require(
    digest(raw_bddl) ==
    b["bddl_sha256"] ==
    c["bddl_sha256"] ==
    EXPECTED_BDDL_HASH,
    "BDDL fingerprint mismatch",
)

print("PASS: baseline 49c0570 verified")
print("PASS: Blocks 4A–4C evidence verified")
print("PASS: original BDDL fingerprint unchanged")
print("PASS: exact new artifact scope")
print("PASS: scientific restrictions preserved")


section("1. VERIFY INSTANCE-BOUNDARY MATCHING RULES")

negative_controls = synthetic_matching_tests()

for name in negative_controls:
    print("PASS:", name)

print("PASS: 8/8 synthetic matching-control tests")
print("PASS: object-instance numbers cannot be conflated")
print("PASS: region names cannot substitute for object instances")


section("2. PARSE VERIFIED BDDL REGION TARGETS")

tokens = tokenize(raw_bddl.decode("utf-8"))
roots = parse(tokens)

require(
    len(roots) == 1
    and isinstance(roots[0], list)
    and roots[0][0].casefold() == "define",
    "BDDL root mismatch",
)
require(
    len(tokens) == b["bddl_token_count"],
    "BDDL token count changed",
)

sections = {}

for entry in roots[0][1:]:
    if (
        isinstance(entry, list)
        and entry
        and isinstance(entry[0], str)
        and entry[0].startswith(":")
    ):
        sections.setdefault(entry[0].casefold(), []).append(entry)

require(
    len(sections.get(":regions", [])) == 1,
    "Expected one regions section",
)

region_entries = sections[":regions"][0][1:]

require(
    len(region_entries) == 16,
    "Expected sixteen BDDL regions",
)

declared_names = set(c["typed_bddl_names"])

regions = {}

for entry in region_entries:
    require(
        isinstance(entry, list)
        and entry
        and isinstance(entry[0], str),
        "Malformed region entry",
    )

    name = entry[0]
    require(name not in regions, "Duplicate BDDL region name")

    fields = {}

    for child in entry[1:]:
        if (
            isinstance(child, list)
            and child
            and isinstance(child[0], str)
        ):
            field_name = child[0].casefold()
            fields.setdefault(field_name, []).append(
                flatten_atoms(child[1:])
            )

    targets = fields.get(":target", [])
    target = None

    if len(targets) == 1 and len(targets[0]) == 1:
        target = targets[0][0]

    regions[name] = {
        "target": target,
        "target_is_declared_fixture": (
            target in declared_names
        ),
        "field_names": sorted(fields),
        "range_section_present": ":ranges" in fields,
        "yaw_rotation_section_present":
            ":yaw_rotation" in fields,
        "target_qualified_site_name": (
            f"{target}_{name}" if target else None
        ),
        "geometric_semantics_verified": False,
    }

require(
    set(regions) == set(c["bddl_region_head_counts"]),
    "Region name inventory changed",
)

print("PASS: sixteen region entries parsed")

for name, details in regions.items():
    print(
        "REGION:",
        name,
        "| target:",
        details["target"],
        "| fields:",
        details["field_names"],
    )

print("PASS: region targets extracted without simulation")


section("3. INSPECT RECORDED XML IDENTIFIERS")

with h5py.File(dataset_path, "r") as handle:
    demo = handle["data/demo_0"]

    require(
        "model_file" in demo.attrs,
        "Embedded model XML attribute missing",
    )

    raw_value = demo.attrs["model_file"]

    require(
        isinstance(raw_value, (bytes, str)),
        "Unexpected model XML attribute representation",
    )

    raw_xml = (
        raw_value.encode("utf-8")
        if isinstance(raw_value, str)
        else bytes(raw_value)
    )

require(
    digest(raw_xml) ==
    c["embedded_xml_sha256"] ==
    EXPECTED_XML_HASH,
    "Embedded XML fingerprint mismatch",
)

root_xml = ET.fromstring(raw_xml)

named_elements = []

for element in root_xml.iter():
    if element.tag not in {
        "body", "geom", "site", "joint"
    }:
        continue

    name = element.get("name")

    if name:
        named_elements.append({
            "kind": element.tag,
            "name": name,
        })

require(
    len(named_elements) == 357,
    "Named XML element count changed",
)

require(
    len({x["name"] for x in named_elements}) == 353,
    "Distinct XML identifier count changed",
)

print("PASS: embedded XML SHA-256 unchanged")
print("PASS: 357 named XML elements")
print("PASS: 353 distinct names")
print("PASS: no model instantiated")


section("4. AUDIT EXACT OBJECT-INSTANCE PREFIXES")

instance_results = {}

for instance in sorted(declared_names):
    matches = [
        item
        for item in named_elements
        if exact_instance_relation(item["name"], instance)
    ]

    kind_counts = dict(
        sorted(Counter(
            item["kind"] for item in matches
        ).items())
    )

    body_main = [
        item["name"]
        for item in matches
        if item["kind"] == "body"
        and item["name"] == instance + "_main"
    ]

    instance_results[instance] = {
        "strict_prefix_candidate_count": len(matches),
        "xml_element_kind_counts": kind_counts,
        "exact_main_body_candidates": body_main,
        "sample_xml_names": [
            item["name"]
            for item in matches[:12]
        ],
        "structural_name_correspondence_found":
            bool(matches),
        "object_instance_identity_verified": False,
    }

    print("BDDL INSTANCE:", instance)
    print("  Strict-prefix candidates:", len(matches))
    print("  XML kinds:", kind_counts)
    print("  Exact _main body:", body_main)

    if not matches:
        print(
            "  FINDING: no instance-specific XML name "
            "found among inspected element kinds"
        )

require(
    instance_results["akita_black_bowl_1"][
        "strict_prefix_candidate_count"
    ] > 0,
    "Previously observed bowl_1 XML identifiers missing",
)

require(
    "akita_black_bowl_1_main"
    in instance_results["akita_black_bowl_1"][
        "exact_main_body_candidates"
    ],
    "Expected bowl_1 main body not found",
)

# Deliberately DO NOT assert that bowl_2 is present or
# absent. Its observed inventory is the research result.
bowl_2 = instance_results["akita_black_bowl_2"]

print(
    "BOWL_2 INSTANCE-SPECIFIC CANDIDATES:",
    bowl_2["strict_prefix_candidate_count"],
)

print("PASS: bowl_1 verified against strict naming rule")
print("PASS: bowl_2 evaluated separately from bowl_1")
print("LIMITATION: no real instance identity authenticated")


section("5. AUDIT TARGET-QUALIFIED REGION SITES")

xml_sites = {
    item["name"]
    for item in named_elements
    if item["kind"] == "site"
}

region_site_results = {}
matched = 0
missing = 0
unresolved = 0

for name, description in regions.items():
    expected = description["target_qualified_site_name"]

    if expected is None:
        assessment = "UNRESOLVED_TARGET"
        unresolved += 1
    elif expected in xml_sites:
        assessment = "EXACT_SITE_NAME_PRESENT"
        matched += 1
    else:
        assessment = "EXPECTED_SITE_NAME_NOT_FOUND"
        missing += 1

    region_site_results[name] = {
        **description,
        "expected_site_name": expected,
        "exact_site_name_present": (
            expected in xml_sites
            if expected is not None else False
        ),
        "assessment": assessment,
        "region_geometry_equivalence_verified": False,
        "region_runtime_semantics_verified": False,
    }

    print(
        "REGION SITE:",
        name,
        "=>",
        expected,
        "|",
        assessment,
    )

require(
    matched + missing + unresolved == 16,
    "Region-site results incomplete",
)

print("Exact target-qualified site names found:", matched)
print("Expected site names not found:", missing)
print("Unresolved region targets:", unresolved)

print("PASS: all sixteen BDDL regions assessed")
print("LIMITATION: name agreement does not verify geometry")


section("6. REVIEW GOAL-OBJECT CORRESPONDENCE")

require(
    b["goal_atoms"] == [{
        "head": "On",
        "arguments": [
            "akita_black_bowl_1",
            "plate_1",
        ],
        "nested_argument_count": 0,
    }],
    "Recorded BDDL goal structure changed",
)

goal_subject = "akita_black_bowl_1"
goal_reference = "plate_1"

goal_naming = {
    "predicate": "On",
    "subject": goal_subject,
    "reference": goal_reference,
    "subject_has_instance_name_candidates": (
        instance_results[goal_subject][
            "strict_prefix_candidate_count"
        ] > 0
    ),
    "reference_has_instance_name_candidates": (
        instance_results[goal_reference][
            "strict_prefix_candidate_count"
        ] > 0
    ),
    "goal_predicate_truth_verified": False,
    "goal_semantics_verified": False,
}

print("Goal:", goal_subject, "On", goal_reference)
print(
    "Subject has strict-prefix candidates:",
    goal_naming[
        "subject_has_instance_name_candidates"
    ],
)
print(
    "Reference has strict-prefix candidates:",
    goal_naming[
        "reference_has_instance_name_candidates"
    ],
)
print("Goal predicate truth: NOT EVALUATED")


section("7. PRESERVE SCIENTIFIC RESTRICTIONS")

print("Static instance-name correspondence: RECORDED")
print("Static region-site correspondence: RECORDED")
print("BDDL object-instance authenticity: UNVERIFIED")
print("Region geometry equivalence: UNVERIFIED")
print("Historical BDDL/XML equivalence: UNVERIFIED")
print("Original simulator reconstruction: UNVERIFIED")
print("Recorded initial-state restoration: UNVERIFIED")
print("Runtime controller compatibility: UNVERIFIED")
print("Live causal reasoning-action faithfulness: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("8. SAVE STRUCTURED BLOCK 4D EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "instance_specific_xml_region_site_correspondence",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status":
        "STATIC_INSTANCE_REGION_CORRESPONDENCE_AUDIT_COMPLETED",
    "prior_block4c_verified": True,
    "bddl_sha256": digest(raw_bddl),
    "embedded_xml_sha256": digest(raw_xml),
    "synthetic_boundary_control_results": negative_controls,
    "synthetic_boundary_controls_passed": len(negative_controls),
    "declared_bddl_object_fixture_count": len(declared_names),
    "instance_correspondence_results": instance_results,
    "bowl_2_strict_prefix_candidate_count":
        bowl_2["strict_prefix_candidate_count"],
    "bddl_region_count": len(regions),
    "region_site_correspondence_results": region_site_results,
    "region_exact_site_matches": matched,
    "region_expected_sites_missing": missing,
    "region_targets_unresolved": unresolved,
    "goal_structural_correspondence": goal_naming,
    "instance_specific_name_matching_verified_in_fixture": True,
    "bddl_object_xml_identity_verified": False,
    "region_geometry_equivalence_verified": False,
    "bddl_regions_semantics_verified": False,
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
    "Unexpected research artifact scope after audit",
)
require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline changed",
)

print("PASS: Block 4D structured evidence saved")
print("PASS: exactly two new research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: no demonstration observations/states/actions read")
print("PASS: no simulator or pretrained policy executed")
print("PASS: no optimizer or training")
print("PASS: task equivalence remains UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 4D INSTANCE/REGION AUDIT COMPLETE")
