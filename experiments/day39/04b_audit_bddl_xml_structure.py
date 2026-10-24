"""Day 39 Block 4B — static BDDL and embedded XML comparison.

Read local BDDL text and the recorded HDF5's embedded model
XML attribute, if available. Inspect names, declarations,
initialization expressions and goal expressions.

Do not read demonstration observations, states, init_state
or actions. Do not import simulator/policy libraries,
construct an environment, execute actions, or train.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from collections import Counter
import ast
import json
import subprocess
import sys
import xml.etree.ElementTree as ET

import h5py


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "211fc2e"

SCRIPT = (
    "experiments/day39/"
    "04b_audit_bddl_xml_structure.py"
)
OUTPUT = (
    "outputs/day39/"
    "04b_bddl_xml_structure.json"
)
PRIOR = (
    "outputs/day39/"
    "04a_bddl_task_provenance.json"
)

EXPECTED_BDDL_SHA256 = (
    "9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b"
)

EXPECTED_XML_SHA256 = (
    "1442a29d61f2ab2ea6045406d44544ba5899223bb81902a3fa01a28e7edb8846"
)

EXPECTED_BDDL_NAME = (
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_"
    "and_place_it_on_the_plate.bddl"
)

LOGICAL_OPERATORS = {
    "and", "or", "not", "imply", "exists", "forall",
    "when", "oneof",
}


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


def sha(data):
    return sha256(data).hexdigest()


def tokenize(text):
    """Small, non-executing S-expression lexer.

    Recognizes parentheses, quoted strings and semicolon
    comments. This is a structural lexer, not a LIBERO
    semantic BDDL validator.
    """
    tokens = []
    position = 0

    while position < len(text):
        char = text[position]

        if char.isspace():
            position += 1
            continue

        if char == ";":
            end = text.find("\n", position)
            position = len(text) if end < 0 else end + 1
            continue

        if char in "()":
            tokens.append(char)
            position += 1
            continue

        if char == '"':
            start = position
            position += 1
            escaped = False
            closed = False

            while position < len(text):
                current = text[position]

                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    position += 1
                    closed = True
                    break

                position += 1

            require(closed, "Unterminated BDDL quoted string")
            tokens.append(text[start:position])
            continue

        start = position

        while (
            position < len(text)
            and not text[position].isspace()
            and text[position] not in "();"
        ):
            position += 1

        require(
            position > start,
            "Unrecognized token at offset " + str(position),
        )
        tokens.append(text[start:position])

        require(
            len(tokens) < 100000,
            "Unexpectedly large BDDL token inventory",
        )

    return tokens


def parse_expressions(tokens):
    """Parse a balanced S-expression without evaluation."""
    position = 0

    def parse(depth=0):
        nonlocal position

        require(depth < 100, "Excessive BDDL nesting")

        require(
            position < len(tokens),
            "Unexpected end of BDDL",
        )

        token = tokens[position]
        position += 1

        if token == ")":
            raise ValueError("Unexpected closing parenthesis")

        if token != "(":
            return token

        children = []

        while True:
            require(
                position < len(tokens),
                "Unclosed BDDL expression",
            )

            if tokens[position] == ")":
                position += 1
                return children

            children.append(parse(depth + 1))

    roots = []

    while position < len(tokens):
        roots.append(parse())

    return roots


def section_inventory(root):
    result = {}

    for child in root[1:]:
        if not isinstance(child, list) or not child:
            continue

        heading = child[0]

        if (
            isinstance(heading, str)
            and heading.startswith(":")
        ):
            result.setdefault(
                heading.lower(), []
            ).append(child)

    return result


def typed_declarations(nodes):
    """Extract simple BDDL name - type declarations.

    Preserve ambiguous nested/untagged elements instead
    of assigning an inferred object type.
    """
    groups = []
    remaining = []
    nested = []

    for node in nodes:
        if isinstance(node, list):
            nested.append(node)
        else:
            remaining.append(node)

    pending = []
    index = 0

    while index < len(remaining):
        token = remaining[index]

        if token == "-" and index + 1 < len(remaining):
            kind = remaining[index + 1]

            if pending:
                groups.append({
                    "names": list(pending),
                    "declared_type": kind,
                })

            pending = []
            index += 2
            continue

        pending.append(token)
        index += 1

    return {
        "typed_groups": groups,
        "untyped_tokens": pending,
        "nested_expression_count": len(nested),
    }


def extract_predicates(node):
    """Collect structural atomic expression heads.

    This does not interpret truth, quantifier scope,
    executable predicate semantics or task satisfaction.
    """
    atoms = []

    def visit(value):
        if not isinstance(value, list) or not value:
            return

        head = value[0]

        if not isinstance(head, str):
            for child in value:
                visit(child)
            return

        if (
            head.lower() in LOGICAL_OPERATORS
            or head.startswith(":")
        ):
            for child in value[1:]:
                visit(child)
            return

        leaf_arguments = [
            item for item in value[1:]
            if isinstance(item, str)
        ]

        atoms.append({
            "head": head,
            "arguments": leaf_arguments,
            "nested_argument_count": sum(
                isinstance(item, list)
                for item in value[1:]
            ),
        })

        for child in value[1:]:
            if isinstance(child, list):
                visit(child)

    visit(node)
    return atoms


def sections_predicates(sections, name):
    all_atoms = []

    for section_node in sections.get(name, []):
        for expression in section_node[1:]:
            all_atoms.extend(extract_predicates(expression))

    return all_atoms


def walk_region_names(node):
    result = []

    def visit(value):
        if not isinstance(value, list):
            return

        if (
            len(value) >= 2
            and isinstance(value[0], str)
            and value[0].lower() == ":region"
            and isinstance(value[1], str)
        ):
            result.append(value[1])

        for child in value:
            if isinstance(child, list):
                visit(child)

    visit(node)
    return result


def local_xml_inventory(dataset_path):
    """Read only a known embedded XML metadata attribute."""
    details = {
        "xml_attribute_found": False,
        "attribute_location": None,
        "xml_byte_length": None,
        "xml_sha256": None,
        "matches_day39_block1_fingerprint": None,
        "xml_parse_success": False,
        "xml_root_tag": None,
        "xml_model_name": None,
        "element_counts": {},
        "named_bodies": [],
        "named_geoms": [],
        "named_sites": [],
        "named_joints": [],
        "observation_values_read": False,
        "state_values_read": False,
        "expert_action_values_read": False,
    }

    with h5py.File(dataset_path, "r") as handle:
        require(
            "data/demo_0" in handle,
            "Recorded demo_0 missing",
        )

        demo = handle["data/demo_0"]

        for label, attrs in (
            ("data/demo_0", demo.attrs),
            ("data", handle["data"].attrs),
        ):
            for key in ("model_file", "model_xml"):
                if key not in attrs:
                    continue

                if attrs.get_id(key).get_storage_size() > 2_000_000:
                    continue

                value = attrs[key]

                if isinstance(value, bytes):
                    raw = bytes(value)
                elif isinstance(value, str):
                    raw = value.encode("utf-8")
                else:
                    continue

                details["xml_attribute_found"] = True
                details["attribute_location"] = label + "/" + key
                details["xml_byte_length"] = len(raw)
                details["xml_sha256"] = sha(raw)
                details[
                    "matches_day39_block1_fingerprint"
                ] = (sha(raw) == EXPECTED_XML_SHA256)

                try:
                    xml_root = ET.fromstring(raw)
                except ET.ParseError as exc:
                    details["xml_parse_error"] = str(exc)[:200]
                    return details

                details["xml_parse_success"] = True
                details["xml_root_tag"] = xml_root.tag
                details["xml_model_name"] = xml_root.get("model")

                for kind, key_name in (
                    ("body", "named_bodies"),
                    ("geom", "named_geoms"),
                    ("site", "named_sites"),
                    ("joint", "named_joints"),
                ):
                    elements = xml_root.findall(".//" + kind)

                    details["element_counts"][kind] = len(
                        elements
                    )

                    details[key_name] = sorted({
                        item.get("name")
                        for item in elements
                        if item.get("name")
                    })

                return details

    return details


section("DAY 39 BLOCK 4B — STATIC STRUCTURE PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 4A closing commit",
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
    git(
        "status", "--porcelain", "--untracked-files=all"
    ) == "?? " + SCRIPT,
    "Unexpected working-tree scope",
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4B evidence",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Run inside smolvla_local",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

prior = json.loads(
    (ROOT / PRIOR).read_text(encoding="utf-8")
)

require(
    prior["status"]
    == "STATIC_BDDL_TASK_PROVENANCE_AUDIT_COMPLETED",
    "Block 4A evidence incomplete",
)
require(
    prior["baseline_commit"] == "1b6507c",
    "Block 4A original baseline mismatch",
)
require(
    prior["search_truncated"] is False,
    "Block 4A candidate discovery truncated",
)
require(
    prior["optimizer_steps"] == 0
    and prior["training_readiness"] is False
    and prior["live_rollout_authorized"] is False
    and prior["adapter_conditioning_authorized"] is False,
    "Research restrictions changed",
)
require(
    all(
        prior["gates"][name] == "UNVERIFIED"
        for name in ("G5", "G6", "G7")
    ),
    "Scientific gate unexpectedly promoted",
)

candidate = prior["reference_candidates"][
    "recorded_name_candidate"
]["matches"]

require(
    len(candidate) == 1,
    "Expected one known BDDL candidate",
)

bddl_path = Path(candidate[0]["path"])
dataset_path = Path(prior["original_dataset"]["path"])

require(
    bddl_path.is_file()
    and bddl_path.name == EXPECTED_BDDL_NAME,
    "BDDL candidate missing or changed",
)
require(dataset_path.is_file(), "Original dataset missing")

raw_bddl = bddl_path.read_bytes()

require(
    sha(raw_bddl) == EXPECTED_BDDL_SHA256
    and sha(raw_bddl) == candidate[0]["file_sha256"],
    "BDDL file fingerprint changed",
)
require(
    len(raw_bddl) <= 1_000_000,
    "Unexpected BDDL file size",
)

print("PASS: Block 4A closing commit verified")
print("PASS: previous provenance evidence verified")
print("PASS: local BDDL SHA-256 unchanged")
print("PASS: original HDF5 dataset located")
print("PASS: exact new research artifact scope")


section("1. PARSE BDDL STRUCTURE WITHOUT EXECUTION")

bddl_text = raw_bddl.decode("utf-8")
tokens = tokenize(bddl_text)
roots = parse_expressions(tokens)

require(
    len(roots) == 1
    and isinstance(roots[0], list)
    and roots[0],
    "Expected one BDDL root expression",
)

root = roots[0]

require(
    isinstance(root[0], str)
    and root[0].lower() == "define",
    "Expected BDDL define root",
)

sections = section_inventory(root)

section_counts = {
    key: len(values)
    for key, values in sorted(sections.items())
}

problem_identifiers = []

for child in root[1:]:
    if (
        isinstance(child, list)
        and len(child) >= 2
        and isinstance(child[0], str)
        and child[0].lower() == "problem"
    ):
        problem_identifiers.append(str(child[1]))

require(
    "LIBERO_Tabletop_Manipulation" in problem_identifiers,
    "Recorded local BDDL problem identifier changed",
)

print("PASS: balanced BDDL syntax parsed")
print("PASS: root definition recognized")
print("Tokens:", len(tokens))
print("Problem:", problem_identifiers)
print("Top-level sections:", section_counts)


section("2. EXTRACT OBJECTS AND FIXTURES")

declarations = {}

for key in (":objects", ":fixtures"):
    flattened = []

    for entry in sections.get(key, []):
        flattened.extend(entry[1:])

    declarations[key] = typed_declarations(flattened)

    typed = declarations[key]["typed_groups"]

    print(key, "typed declaration groups:", len(typed))

    for group in typed[:30]:
        print(
            "  Names:",
            group["names"],
            "Type:",
            group["declared_type"],
        )

    if declarations[key]["untyped_tokens"]:
        print(
            "  Unclassified tokens:",
            declarations[key]["untyped_tokens"][:30],
        )

object_names = sorted({
    str(name)
    for key in (":objects", ":fixtures")
    for group in declarations[key]["typed_groups"]
    for name in group["names"]
})

print("Distinct typed object/fixture names:", len(object_names))
print("PASS: declarations extracted without semantic inference")


section("3. EXAMINE INITIALIZATION AND GOAL EXPRESSIONS")

init_atoms = sections_predicates(sections, ":init")
goal_atoms = sections_predicates(sections, ":goal")

init_heads = dict(sorted(Counter(
    item["head"] for item in init_atoms
).items()))

goal_heads = dict(sorted(Counter(
    item["head"] for item in goal_atoms
).items()))

region_names = []

for section_node in sections.get(":regions", []):
    region_names.extend(walk_region_names(section_node))

print("Initialization atomic expressions:", len(init_atoms))
print("Initialization predicate heads:", init_heads)
print("Goal atomic expressions:", len(goal_atoms))
print("Goal predicate heads:", goal_heads)
print("Region declarations found:", len(region_names))
print("Region names:", sorted(set(region_names))[:30])

for item in goal_atoms[:30]:
    print(
        "GOAL ATOM:",
        item["head"],
        item["arguments"],
    )

print("PASS: goal and initialization structures inventoried")
print("LIMITATION: BDDL predicate semantics NOT evaluated")


section("4. INSPECT RECORDED EMBEDDED XML METADATA")

xml_details = local_xml_inventory(dataset_path)

if xml_details["xml_attribute_found"]:
    print(
        "Embedded XML attribute:",
        xml_details["attribute_location"],
    )
    print(
        "Embedded XML bytes:",
        xml_details["xml_byte_length"],
    )
    print(
        "Embedded XML SHA256:",
        xml_details["xml_sha256"],
    )
    print(
        "Matches Day 39 Block 1 fingerprint:",
        xml_details[
            "matches_day39_block1_fingerprint"
        ],
    )
    print(
        "XML parse success:",
        xml_details["xml_parse_success"],
    )
    print(
        "XML model:",
        xml_details["xml_model_name"],
    )
    print(
        "XML element counts:",
        xml_details["element_counts"],
    )
else:
    print("Embedded XML: NOT FOUND IN CHECKED ATTRIBUTES")

print("PASS: only model XML metadata attribute inspected")
print("PASS: no demonstration states or actions read")


section("5. COMPARE DECLARATIONS WITH XML IDENTIFIERS")

xml_names = set(
    xml_details["named_bodies"]
    + xml_details["named_geoms"]
    + xml_details["named_sites"]
    + xml_details["named_joints"]
)

exact_matches = sorted(
    set(object_names) & xml_names
)

unmatched_names = sorted(
    set(object_names) - xml_names
)

comparison = {
    "typed_bddl_names": object_names,
    "xml_named_identifier_count": len(xml_names),
    "exact_identifier_matches": exact_matches,
    "bddl_names_without_exact_xml_identifier":
        unmatched_names,
    "exact_name_matching_is_task_equivalence": False,
    "bddl_to_xml_semantic_consistency_verified": False,
}

print("BDDL typed names:", len(object_names))
print("XML named identifiers:", len(xml_names))
print("Exact name matches:", len(exact_matches))
print("BDDL names without exact XML match:", unmatched_names)
print("LIMITATION: XML object naming may use prefixes/suffixes")
print("LIMITATION: exact naming is not semantic equivalence")


section("6. RECORD SCIENTIFIC LIMITATIONS")

print("Local BDDL structural parse: VERIFIED")
print("BDDL declared problem identifier: VERIFIED")
print("BDDL declaration inventory: RECORDED")
print("Initialization/goal predicate inventory: RECORDED")

print("BDDL parser semantic equivalence: UNVERIFIED")
print("Recorded episode-to-BDDL identity: UNVERIFIED")
print("Original BDDL historical equivalence: UNVERIFIED")
print("BDDL-to-XML semantic consistency: UNVERIFIED")
print("Original simulator reconstruction: UNVERIFIED")
print("Recorded initial-state restoration: UNVERIFIED")
print("Runtime controller compatibility: UNVERIFIED")
print("Real causal reasoning-action faithfulness: UNVERIFIED")
print("Global policy input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE STRUCTURED BLOCK 4B EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "static_bddl_xml_structure_comparison",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "STATIC_BDDL_XML_STRUCTURE_AUDIT_COMPLETED",
    "prior_block4a_verified": True,
    "bddl_path": str(bddl_path),
    "bddl_sha256": sha(raw_bddl),
    "bddl_byte_length": len(raw_bddl),
    "bddl_token_count": len(tokens),
    "bddl_root_expression_count": len(roots),
    "bddl_problem_identifiers": problem_identifiers,
    "bddl_top_level_sections": section_counts,
    "typed_declarations": declarations,
    "typed_object_names": object_names,
    "region_names": sorted(set(region_names)),
    "init_atom_count": len(init_atoms),
    "goal_atom_count": len(goal_atoms),
    "init_predicate_heads": init_heads,
    "goal_predicate_heads": goal_heads,
    "init_atoms": init_atoms,
    "goal_atoms": goal_atoms,
    "embedded_xml": xml_details,
    "static_identifier_comparison": comparison,
    "local_bddl_structural_parse_verified": True,
    "bddl_semantics_verified": False,
    "dataset_bddl_identity_verified": False,
    "original_bddl_equivalence_verified": False,
    "bddl_xml_semantic_consistency_verified": False,
    "runtime_initialization_parity_verified": False,
    "live_causal_reasoning_action_faithfulness_verified": False,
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

with (ROOT / OUTPUT).open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

expected = {"?? " + SCRIPT, "?? " + OUTPUT}

actual = set(
    git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    ).splitlines()
)

require(
    actual == expected,
    "Unexpected repository changes: " + repr(sorted(actual)),
)
require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline changed",
)

print("PASS: Block 4B structured evidence saved")
print("PASS: exactly two untracked research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: no demonstration action or state values read")
print("PASS: no simulator construction or stepping")
print("PASS: no policy inference or training")
print("PASS: BDDL task equivalence remains UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 4B STATIC STRUCTURE AUDIT COMPLETE")
