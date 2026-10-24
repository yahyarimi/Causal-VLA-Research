"""Day 39 Block 4C — static BDDL regions and XML naming audit.

Read only the verified local BDDL file and recorded embedded
MuJoCo XML metadata. No simulator, rollout, model inference,
demonstration observations/states/actions, or training.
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
import xml.etree.ElementTree as ET

import h5py


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "6bf7f42"

SCRIPT = "experiments/day39/04c_audit_regions_object_naming.py"
OUTPUT = "outputs/day39/04c_regions_object_naming.json"

PRIOR = "outputs/day39/04b_bddl_xml_structure.json"
PRIOR_A = "outputs/day39/04a_bddl_task_provenance.json"

EXPECTED_BDDL_HASH = (
    "9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b"
)
EXPECTED_XML_HASH = (
    "1442a29d61f2ab2ea6045406d44544ba5899223bb81902a3fa01a28e7edb8846"
)


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def status():
    return set(
        git("status", "--porcelain", "--untracked-files=all")
        .splitlines()
    )


def section(title):
    print("\n" + "=" * 68, flush=True)
    print(title, flush=True)
    print("=" * 68, flush=True)


def digest(data):
    return sha256(data).hexdigest()


def lex(text):
    tokens = []
    i = 0

    while i < len(text):
        character = text[i]

        if character.isspace():
            i += 1
            continue

        if character == ";":
            next_line = text.find("\n", i)
            i = len(text) if next_line < 0 else next_line + 1
            continue

        if character in "()":
            tokens.append(character)
            i += 1
            continue

        if character == '"':
            start = i
            i += 1
            escape = False

            while i < len(text):
                ch = text[i]
                i += 1

                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    break
            else:
                raise ValueError("Unterminated quoted BDDL token")

            tokens.append(text[start:i])
            continue

        start = i

        while (
            i < len(text)
            and not text[i].isspace()
            and text[i] not in "();"
        ):
            i += 1

        require(i > start, "Invalid BDDL token")
        tokens.append(text[start:i])

    return tokens


def parse(tokens):
    position = 0

    def expression(depth=0):
        nonlocal position

        require(depth < 100, "BDDL nesting limit exceeded")
        require(position < len(tokens), "Unexpected BDDL ending")

        token = tokens[position]
        position += 1

        require(token != ")", "Unmatched BDDL closing parenthesis")

        if token != "(":
            return token

        children = []

        while position < len(tokens):
            if tokens[position] == ")":
                position += 1
                return children
            children.append(expression(depth + 1))

        raise ValueError("Unclosed BDDL expression")

    roots = []

    while position < len(tokens):
        roots.append(expression())

    return roots


def collect_atoms(tree):
    values = []

    def visit(node):
        if isinstance(node, str):
            values.append(node)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(tree)
    return values


def classify_region_entry(entry):
    """Describe nesting; do not assign task semantics."""
    if not isinstance(entry, list):
        return {
            "entry_type": "atom",
            "atom": str(entry)[:200],
        }

    header = entry[0] if entry else None

    if isinstance(header, list):
        header = "<nested-head>"

    return {
        "entry_type": "expression",
        "head": header,
        "top_level_children": len(entry),
        "immediate_subexpression_heads": [
            (
                child[0]
                if child and isinstance(child[0], str)
                else "<nested>"
            )
            for child in entry[1:]
            if isinstance(child, list)
        ][:40],
        "first_flat_atoms": collect_atoms(entry)[:25],
        "expression_sha256": digest(
            json.dumps(
                entry,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ),
    }


def object_stem(name):
    """Remove an ordinary instance-number suffix only."""
    return re.sub(r"_\d+$", "", name.casefold())


def compact(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


section("DAY 39 BLOCK 4C — REGIONS AND NAMING PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Git baseline",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Origin synchronization mismatch",
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected repository scope: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4C evidence",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Run in smolvla_local",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

prior = json.loads(
    (ROOT / PRIOR).read_text(encoding="utf-8")
)
prior_a = json.loads(
    (ROOT / PRIOR_A).read_text(encoding="utf-8")
)

require(
    prior["status"] == "STATIC_BDDL_XML_STRUCTURE_AUDIT_COMPLETED",
    "Block 4B evidence incomplete",
)
require(
    prior["baseline_commit"] == "211fc2e",
    "Unexpected Block 4B baseline",
)
require(
    prior_a["status"] ==
    "STATIC_BDDL_TASK_PROVENANCE_AUDIT_COMPLETED",
    "Block 4A evidence incomplete",
)

for evidence in (prior, prior_a):
    require(
        evidence["optimizer_steps"] == 0
        and evidence["adapter_conditioning_authorized"] is False
        and evidence["live_rollout_authorized"] is False,
        "Scientific restrictions changed",
    )
    require(
        all(
            evidence["gates"][gate] == "UNVERIFIED"
            for gate in ("G5", "G6", "G7")
        ),
        "Research gate unexpectedly promoted",
    )

bddl_path = Path(prior["bddl_path"])
dataset_path = Path(prior_a["original_dataset"]["path"])

require(
    bddl_path.is_file() and dataset_path.is_file(),
    "Original source missing",
)

raw_bddl = bddl_path.read_bytes()

require(
    digest(raw_bddl) ==
    prior["bddl_sha256"] ==
    EXPECTED_BDDL_HASH,
    "BDDL fingerprint mismatch",
)

print("PASS: Block 4B closing commit verified")
print("PASS: Blocks 4A and 4B evidence verified")
print("PASS: BDDL source fingerprint unchanged")
print("PASS: original HDF5 dataset located")
print("PASS: exact new artifact scope")


section("1. PARSE NESTED BDDL REGION DEFINITIONS")

tokens = lex(raw_bddl.decode("utf-8"))
roots = parse(tokens)

require(
    len(roots) == 1
    and isinstance(roots[0], list)
    and roots[0][0].casefold() == "define",
    "Unexpected BDDL root",
)

require(
    len(tokens) == prior["bddl_token_count"],
    "Previous BDDL token count changed",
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
    "Expected one BDDL regions section",
)

region_node = sections[":regions"][0]
region_entries = region_node[1:]
region_descriptors = [
    classify_region_entry(item)
    for item in region_entries
]

region_tokens = collect_atoms(region_node)

region_head_counts = dict(
    sorted(Counter(
        descriptor["head"]
        for descriptor in region_descriptors
        if descriptor["entry_type"] == "expression"
    ).items())
)

print("BDDL region section entries:", len(region_entries))
print("Region entry head counts:", region_head_counts)
print("Region section atomic tokens:", len(region_tokens))

for index, descriptor in enumerate(region_descriptors[:30]):
    print("REGION ENTRY", index)
    print("  Head:", descriptor.get("head"))
    print("  Immediate subheads:",
          descriptor.get("immediate_subexpression_heads", []))
    print("  First atoms:", descriptor.get("first_flat_atoms", []))

print("PASS: nested region structure inventoried")
print("LIMITATION: region names and geometry semantics not inferred")


section("2. EXAMINE BDDL DECLARATION REFERENCES")

typed_names = sorted(prior["typed_object_names"])
typed_set = set(typed_names)

bddl_atoms = collect_atoms(roots[0])
region_atoms = set(region_tokens)

object_occurrences = {
    name: {
        "entire_bddl_token_count": bddl_atoms.count(name),
        "regions_token_count": region_tokens.count(name),
    }
    for name in typed_names
}

region_object_references = sorted(
    typed_set & region_atoms
)

print("Typed BDDL objects/fixtures:", len(typed_names))
print("Typed names appearing in :regions:",
      region_object_references)

for name, counts in object_occurrences.items():
    print("BDDL NAME:", name, counts)

print("PASS: literal BDDL token references inventoried")
print("LIMITATION: lexical references are not validated relations")


section("3. EXTRACT VERIFIED EMBEDDED XML IDENTIFIERS")

with h5py.File(dataset_path, "r") as handle:
    demo = handle["data/demo_0"]

    require(
        "model_file" in demo.attrs,
        "Embedded XML metadata missing",
    )

    value = demo.attrs["model_file"]

    require(
        isinstance(value, (str, bytes)),
        "Unexpected embedded XML metadata type",
    )

    raw_xml = (
        value.encode("utf-8")
        if isinstance(value, str)
        else bytes(value)
    )

require(
    digest(raw_xml) == EXPECTED_XML_HASH,
    "Embedded XML fingerprint changed",
)

xml_root = ET.fromstring(raw_xml)

xml_identifiers = []

for element in xml_root.iter():
    if element.tag not in {"body", "geom", "site", "joint"}:
        continue

    name = element.get("name")

    if name:
        xml_identifiers.append({
            "kind": element.tag,
            "name": name,
        })

require(
    len(set(item["name"] for item in xml_identifiers)) ==
    prior["static_identifier_comparison"][
        "xml_named_identifier_count"
    ],
    "XML unique-name inventory differs from Block 4B",
)

print("PASS: embedded XML fingerprint unchanged")
print("XML named elements:", len(xml_identifiers))
print("Distinct XML identifiers:",
      len(set(x["name"] for x in xml_identifiers)))
print("PASS: static XML parsed without simulator")


section("4. INVESTIGATE NON-EXACT NAMING RELATIONSHIPS")

naming_results = {}
total_heuristic_matches = 0

for bddl_name in typed_names:
    stem = object_stem(bddl_name)
    normalized_stem = compact(stem)
    normalized_full = compact(bddl_name)

    candidates = []

    for element in xml_identifiers:
        xml_name = element["name"]
        folded = xml_name.casefold()
        normalized_xml = compact(xml_name)

        relation = None

        if folded == bddl_name.casefold():
            relation = "exact"
        elif bddl_name.casefold() in folded:
            relation = "full_name_substring"
        elif (
            len(normalized_full) >= 5
            and normalized_full in normalized_xml
        ):
            relation = "normalized_full_substring"
        elif (
            len(normalized_stem) >= 5
            and normalized_stem in normalized_xml
        ):
            relation = "object_type_stem_substring"

        if relation:
            candidates.append({
                "xml_name": xml_name,
                "xml_element_kind": element["kind"],
                "relationship": relation,
            })

    total_heuristic_matches += len(candidates)

    naming_results[bddl_name] = {
        "stem": stem,
        "candidate_count": len(candidates),
        "candidate_examples": candidates[:25],
        "examples_truncated": len(candidates) > 25,
        "object_identity_verified": False,
    }

    print("BDDL:", bddl_name)
    print("  Heuristic candidate count:", len(candidates))

    for item in candidates[:8]:
        print(
            "  ",
            item["xml_element_kind"],
            item["xml_name"],
            "—",
            item["relationship"],
        )

    if len(candidates) > 8:
        print("  ... additional candidates retained in evidence")

print("Total heuristic matches:", total_heuristic_matches)
print("PASS: XML name candidates classified")
print("LIMITATION: substring relations do not prove identity")


section("5. DOCUMENT SCIENTIFIC LIMITATIONS")

print("Nested BDDL region inventory: RECORDED")
print("BDDL literal object references: RECORDED")
print("XML candidate naming relationships: RECORDED")
print("Historical BDDL/XML equivalence: UNVERIFIED")
print("BDDL regions interpreted by LIBERO: NOT VERIFIED")
print("BDDL object-to-XML identity: UNVERIFIED")
print("Episode task equivalence: UNVERIFIED")
print("Runtime simulator reconstruction: UNVERIFIED")
print("Recorded state restoration: UNVERIFIED")
print("Actual SmolVLA/LIBERO integration: UNVERIFIED")
print("Real causal faithfulness: UNVERIFIED")
print("Global policy-input enforcement: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED BLOCK 4C EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "static_bddl_regions_xml_naming",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "STATIC_BDDL_REGIONS_NAMING_AUDIT_COMPLETED",
    "prior_block4b_verified": True,
    "bddl_sha256": digest(raw_bddl),
    "embedded_xml_sha256": digest(raw_xml),
    "bddl_region_section_count": 1,
    "bddl_region_top_level_entry_count": len(region_entries),
    "bddl_region_entry_descriptors": region_descriptors,
    "bddl_region_head_counts": region_head_counts,
    "bddl_region_tokens": region_tokens,
    "typed_bddl_names": typed_names,
    "typed_names_referenced_in_regions": region_object_references,
    "typed_name_token_occurrences": object_occurrences,
    "xml_named_element_count": len(xml_identifiers),
    "naming_candidate_results": naming_results,
    "total_heuristic_naming_candidates": total_heuristic_matches,
    "naming_heuristics_prove_identity": False,
    "bddl_regions_semantics_verified": False,
    "bddl_object_xml_identity_verified": False,
    "dataset_bddl_identity_verified": False,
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

require(
    status() == {"?? " + SCRIPT, "?? " + OUTPUT},
    "Unexpected research artifact scope after audit",
)
require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline changed",
)

print("PASS: structured Block 4C evidence saved")
print("PASS: exactly two new research artifacts")
print("PASS: previous committed research unchanged")
print("PASS: no original observation/state/action values read")
print("PASS: no simulator or policy inference")
print("PASS: no optimizer or training")
print("PASS: task equivalence remains UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 4C REGIONS/NAMING AUDIT COMPLETE")
