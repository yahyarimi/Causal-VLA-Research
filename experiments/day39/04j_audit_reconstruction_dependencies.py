"""Day 39 Block 4J — static reconstruction dependency audit.

Consolidate committed Block 4A–4I evidence, verify local
source fingerprints, and identify unresolved prerequisites.

No original HDF5 access.
No LIBERO, MuJoCo, robosuite or policy imports.
No simulation, inference, adaptation, optimizer or training.
"""

from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import ast
import json
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "ec09f5c"

SCRIPT = "experiments/day39/04j_audit_reconstruction_dependencies.py"
OUTPUT = "outputs/day39/04j_reconstruction_dependencies.json"

BLOCKS = {
    "4A": (
        "outputs/day39/04a_bddl_task_provenance.json",
        "STATIC_BDDL_TASK_PROVENANCE_AUDIT_COMPLETED",
    ),
    "4B": (
        "outputs/day39/04b_bddl_xml_structure.json",
        "STATIC_BDDL_XML_STRUCTURE_AUDIT_COMPLETED",
    ),
    "4C": (
        "outputs/day39/04c_regions_object_naming.json",
        "STATIC_BDDL_REGIONS_NAMING_AUDIT_COMPLETED",
    ),
    "4D": (
        "outputs/day39/04d_instance_region_correspondence.json",
        "STATIC_INSTANCE_REGION_CORRESPONDENCE_AUDIT_COMPLETED",
    ),
    "4E": (
        "outputs/day39/04e_region_geometry_provenance.json",
        "STATIC_REGION_GEOMETRY_PROVENANCE_AUDIT_COMPLETED",
    ),
    "4F": (
        "outputs/day39/04f_libero_region_source.json",
        "STATIC_LIBERO_REGION_SOURCE_AUDIT_COMPLETED",
    ),
    "4G": (
        "outputs/day39/04g_tabletop_source_path.json",
        "STATIC_TABLETOP_SOURCE_PATH_AUDIT_COMPLETED",
    ),
    "4H": (
        "outputs/day39/04h_region_placement_logic.json",
        "STATIC_REGION_PLACEMENT_IMPLEMENTATION_AUDIT_COMPLETED",
    ),
    "4I": (
        "outputs/day39/04i_coordinate_frame_offsets.json",
        "STATIC_COORDINATE_FRAME_OFFSET_AUDIT_COMPLETED",
    ),
}

BDDL_HASH = (
    "9b59eb1287802868ad9bc78d58e6d36d4ba31134e679cfdbdf4b0feb660c959b"
)
XML_HASH = (
    "1442a29d61f2ab2ea6045406d44544ba5899223bb81902a3fa01a28e7edb8846"
)

ALLOWED_STATUSES = {
    "STATIC_SUPPORTED",
    "OPEN",
    "NOT_AUTHORIZED",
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


def digest(data):
    return sha256(data).hexdigest()


def dependency(
    identifier,
    description,
    state,
    evidence,
    prerequisites=(),
):
    return {
        "id": identifier,
        "description": description,
        "status": state,
        "evidence_blocks": list(evidence),
        "prerequisites": list(prerequisites),
        "runtime_verified": False,
    }


section("DAY 39 BLOCK 4J — DEPENDENCY AUDIT PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 4I closing commit",
)
require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)
require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "Local/remote synchronization mismatch",
)
require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged modifications",
)
require(
    not git("diff", "--name-only"),
    "Unexpected tracked-file modifications",
)
require(
    status() == {"?? " + SCRIPT},
    "Unexpected research artifact scope: "
    + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite Block 4J evidence",
)
require(
    Path(sys.prefix).name == "smolvla_local",
    "Run inside smolvla_local",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

print("PASS: Git baseline ec09f5c verified")
print("PASS: origin/main synchronized")
print("PASS: exactly one untracked Block 4J script")
print("PASS: prior committed files unchanged")


section("1. VERIFY ALL NINE COMMITTED RESEARCH BLOCKS")

records = {}
manifest = {}

for block, (relative, expected_status) in BLOCKS.items():
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing evidence file: " + relative,
    )

    require(
        git("ls-files", "--error-unmatch", "--", relative)
        == relative,
        "Evidence file not tracked by Git: " + relative,
    )

    raw = path.read_bytes()
    record = json.loads(raw)

    require(
        record["status"] == expected_status,
        "Unexpected evidence status: " + block,
    )
    require(
        record["research_day"] == 39
        and record["block"] == 4,
        "Incorrect research day/block: " + block,
    )
    require(
        record["optimizer_steps"] == 0
        and record["training_readiness"] is False
        and record["live_rollout_authorized"] is False
        and record["adapter_conditioning_authorized"] is False,
        "Scientific restriction changed: " + block,
    )
    require(
        all(
            record["gates"][gate] == "UNVERIFIED"
            for gate in ("G5", "G6", "G7")
        ),
        "Research gate unexpectedly promoted: " + block,
    )

    commit = git(
        "log",
        "-1",
        "--format=%h",
        "--",
        relative,
    )

    require(bool(commit), "Missing Git provenance: " + block)

    records[block] = record
    manifest[block] = {
        "path": relative,
        "sha256": digest(raw),
        "last_commit": commit,
        "status": expected_status,
        "git_tracked": True,
    }

    print(
        "PASS: Block",
        block,
        "| committed:",
        commit,
        "| restrictions preserved",
    )

require(len(records) == 9, "Nine-block inventory incomplete")

print("PASS: Blocks 4A–4I evidence verified")
print("PASS: nine committed evidence fingerprints recorded")
print("PASS: no scientific gate promoted")


section("2. VERIFY CONSISTENT BDDL/XML PROVENANCE")

a = records["4A"]
b = records["4B"]
c = records["4C"]
d = records["4D"]
e = records["4E"]
f = records["4F"]
g = records["4G"]
h = records["4H"]
i = records["4I"]

bddl_path = Path(b["bddl_path"])

require(
    bddl_path.is_file()
    and digest(bddl_path.read_bytes()) == BDDL_HASH,
    "Original BDDL candidate fingerprint changed",
)

for block, record in (
    ("4B", b),
    ("4C", c),
    ("4D", d),
    ("4E", e),
    ("4F", f),
):
    require(
        record["bddl_sha256"] == BDDL_HASH,
        "Inconsistent BDDL fingerprint: " + block,
    )

# Earlier blocks may use different structured-evidence schemas.
# Missing metadata must be distinguished from a conflicting fingerprint.
# Verify every available embedded XML hash against the pinned value.
xml_fingerprint_records = {
    "4B": b,
    "4C": c,
    "4D": d,
    "4E": e,
    "4F": f,
}

xml_fingerprint_present = {}
xml_fingerprint_missing = []

for block, record in xml_fingerprint_records.items():
    if "embedded_xml_sha256" not in record:
        xml_fingerprint_missing.append(block)
        print(
            "SCHEMA NOTE: Block",
            block,
            "does not contain embedded_xml_sha256",
        )
        continue

    recorded_hash = record["embedded_xml_sha256"]

    require(
        recorded_hash == XML_HASH,
        "Inconsistent recorded XML fingerprint: " + block,
    )

    xml_fingerprint_present[block] = recorded_hash

    print(
        "PASS: Block",
        block,
        "embedded XML fingerprint matches pinned SHA-256",
    )

require(
    "4E" in xml_fingerprint_present
    and "4F" in xml_fingerprint_present,
    "Required later-block XML provenance anchors missing",
)

require(
    len(xml_fingerprint_present) >= 2,
    "Insufficient recorded XML fingerprint evidence",
)

print(
    "PASS: available XML fingerprints agree:",
    len(xml_fingerprint_present),
)
print(
    "Historical evidence records lacking this exact key:",
    xml_fingerprint_missing,
)

print("PASS: BDDL candidate SHA-256 preserved")
print("PASS: embedded XML fingerprint agreement preserved")
print("PASS: historical task identity NOT inferred")
print("PASS: original demonstration HDF5 NOT opened")


section("3. VERIFY STATIC STRUCTURAL EVIDENCE")

require(
    d["declared_bddl_object_fixture_count"] == 8,
    "Expected eight named BDDL objects/fixtures",
)
require(
    d["synthetic_boundary_controls_passed"] == 8,
    "Instance-boundary controls incomplete",
)
require(
    d["bowl_2_strict_prefix_candidate_count"] == 44,
    "Second bowl naming evidence changed",
)
require(
    d["bddl_region_count"] == 16
    and d["region_exact_site_matches"] == 16
    and d["region_expected_sites_missing"] == 0
    and d["region_targets_unresolved"] == 0,
    "Region-site naming evidence incomplete",
)
require(
    e["bddl_region_count"] == 16
    and e["bddl_ranges_declared_count"] == 11
    and e["bddl_without_ranges_count"] == 5
    and e["xml_region_site_name_matches"] == 16,
    "Region numerical evidence incomplete",
)
require(
    i["previous_numeric_xy_correspondence_count"] == 11,
    "Raw numerical correspondence incomplete",
)
require(
    len(i["static_reference_frame_ledger"]) == 7,
    "Reference-frame ledger incomplete",
)

for step in i["static_reference_frame_ledger"]:
    require(
        step["runtime_transform_verified"] is False,
        "Unverified frame transform improperly promoted",
    )

require(
    g["static_call_reference_edges_found"] == 5
    and g["static_call_reference_edges_examined"] == 5,
    "Source call-reference evidence incomplete",
)
require(
    g["dynamic_evaluation_reference_count"] == 2,
    "Dynamic-evaluation inventory changed",
)

print("PASS: eight BDDL object/fixture naming records")
print("PASS: 8/8 synthetic instance-boundary controls")
print("PASS: 16/16 target-qualified XML region sites")
print("PASS: 11/11 raw XY numerical correspondences")
print("PASS: seven-stage reference-frame ledger")
print("PASS: 5/5 static call references")
print("PASS: two dynamic-evaluation references retained")


section("4. VERIFY LOCAL SOURCE FINGERPRINTS")

source_root = Path(i["source_root"]).resolve()

require(
    source_root.is_dir()
    and source_root.name == "libero"
    and source_root == Path(g["libero_source_root"]).resolve()
    and source_root == Path(h["source_root"]).resolve(),
    "LIBERO source root changed",
)

source_hashes = dict(g["source_sha256"])

rectangle_defs = h[
    "rectangle2xyrange_discovery"
]["definitions"]

require(
    len(rectangle_defs) == 1
    and rectangle_defs[0]["file"] == "envs/utils.py",
    "Rectangle conversion provenance changed",
)

source_hashes["envs/utils.py"] = (
    rectangle_defs[0]["source_sha256"]
)

require(
    len(source_hashes) == 9,
    "Expected nine distinct source fingerprints",
)

for relative, expected_hash in sorted(source_hashes.items()):
    path = source_root / relative
    require(
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(source_root),
        "Missing or unsafe LIBERO source: " + relative,
    )
    require(
        digest(path.read_bytes()) == expected_hash,
        "LIBERO source changed: " + relative,
    )

    print("PASS: source fingerprint", relative)

for relative, entry in i["source_results"].items():
    require(
        entry["sha256"] == source_hashes[relative],
        "Block 4I source provenance mismatch: " + relative,
    )

print("PASS: nine local source fingerprints unchanged")
print("PASS: historical source version still UNVERIFIED")


section("5. BUILD RECONSTRUCTION DEPENDENCY LEDGER")

dependencies = [
    dependency(
        "bddl_candidate",
        "Local candidate BDDL content and fingerprint",
        "STATIC_SUPPORTED",
        ["4A", "4B"],
    ),
    dependency(
        "recorded_xml_metadata",
        "Recorded demonstration XML metadata fingerprint",
        "STATIC_SUPPORTED",
        ["4A", "4B"],
    ),
    dependency(
        "instance_naming",
        "Instance-specific BDDL/XML naming correspondence",
        "STATIC_SUPPORTED",
        ["4C", "4D"],
        ["bddl_candidate", "recorded_xml_metadata"],
    ),
    dependency(
        "region_site_names",
        "Exact target-qualified XML region-site names",
        "STATIC_SUPPORTED",
        ["4D"],
        ["instance_naming"],
    ),
    dependency(
        "raw_region_geometry",
        "Raw XY region centre and half-extent agreement",
        "STATIC_SUPPORTED",
        ["4E", "4I"],
        ["region_site_names"],
    ),
    dependency(
        "local_source_inventory",
        "Fingerprint-pinned local LIBERO source inventory",
        "STATIC_SUPPORTED",
        ["4F", "4G", "4H", "4I"],
    ),
    dependency(
        "static_source_path",
        "Static AST references for parsing and placement",
        "STATIC_SUPPORTED",
        ["4G", "4H"],
        ["local_source_inventory"],
    ),
    dependency(
        "reference_frame_ledger",
        "Seven-stage descriptive reference-frame ledger",
        "STATIC_SUPPORTED",
        ["4I"],
        ["raw_region_geometry", "static_source_path"],
    ),
    dependency(
        "historical_bddl_identity",
        "Prove candidate BDDL is the recorded task definition",
        "OPEN",
        ["4A", "4B", "4D"],
        ["bddl_candidate", "recorded_xml_metadata"],
    ),
    dependency(
        "historical_source_identity",
        "Identify the code revision/dependencies used to record episode",
        "OPEN",
        ["4F", "4G"],
        ["local_source_inventory"],
    ),
    dependency(
        "dynamic_evaluation_safety",
        "Assess BDDL parsing and sampler-registration eval input trust",
        "OPEN",
        ["4G", "4H"],
        ["static_source_path"],
    ),
    dependency(
        "coordinate_frame_semantics",
        "Verify local/world frames, inherited defaults and transforms",
        "OPEN",
        ["4E", "4H", "4I"],
        ["reference_frame_ledger", "historical_source_identity"],
    ),
    dependency(
        "runtime_region_semantics",
        "Verify runtime region construction and placement semantics",
        "OPEN",
        ["4E", "4H", "4I"],
        [
            "coordinate_frame_semantics",
            "dynamic_evaluation_safety",
        ],
    ),
    dependency(
        "recorded_initialization_parity",
        "Verify recorded initialization can be restored faithfully",
        "OPEN",
        ["4A", "4B", "4I"],
        [
            "historical_bddl_identity",
            "historical_source_identity",
            "runtime_region_semantics",
        ],
    ),
    dependency(
        "controller_action_compatibility",
        "Verify simulator/controller action and timing interfaces",
        "OPEN",
        [],
        ["recorded_initialization_parity"],
    ),
    dependency(
        "global_policy_input_enforcement",
        "Verify policy-input restrictions across integrated runtime",
        "OPEN",
        [],
        ["controller_action_compatibility"],
    ),
    dependency(
        "global_adapter_enforcement",
        "Verify action-adapter restrictions across integrated runtime",
        "OPEN",
        [],
        ["controller_action_compatibility"],
    ),
    dependency(
        "non_oracle_reasoning_generation",
        "Verify reasoning generation without privileged oracle signals",
        "OPEN",
        [],
        ["global_policy_input_enforcement"],
    ),
    dependency(
        "live_libero_rollout",
        "Execute an actual LIBERO action rollout",
        "NOT_AUTHORIZED",
        [],
        [
            "recorded_initialization_parity",
            "controller_action_compatibility",
            "global_policy_input_enforcement",
            "global_adapter_enforcement",
            "non_oracle_reasoning_generation",
        ],
    ),
    dependency(
        "live_causal_faithfulness_evaluation",
        "Evaluate action-level causal reasoning faithfulness",
        "NOT_AUTHORIZED",
        [],
        ["live_libero_rollout"],
    ),
    dependency(
        "training",
        "Create an optimizer and perform training",
        "NOT_AUTHORIZED",
        [],
        ["live_causal_faithfulness_evaluation"],
    ),
]

by_id = {item["id"]: item for item in dependencies}

require(
    len(by_id) == len(dependencies),
    "Duplicate dependency identifiers",
)

for item in dependencies:
    require(
        item["status"] in ALLOWED_STATUSES,
        "Invalid dependency status",
    )
    require(
        all(
            predecessor in by_id
            for predecessor in item["prerequisites"]
        ),
        "Unresolved prerequisite identifier: " + item["id"],
    )
    require(
        item["runtime_verified"] is False,
        "Runtime verification improperly promoted",
    )

# Verify that the declared dependency graph is acyclic.
visited = set()
visiting = set()


def inspect_graph(identifier):
    if identifier in visited:
        return

    require(
        identifier not in visiting,
        "Dependency cycle found: " + identifier,
    )

    visiting.add(identifier)

    for predecessor in by_id[identifier]["prerequisites"]:
        inspect_graph(predecessor)

    visiting.remove(identifier)
    visited.add(identifier)


for identifier in by_id:
    inspect_graph(identifier)

counts = Counter(
    item["status"]
    for item in dependencies
)

for item in dependencies:
    print(
        item["status"],
        "|",
        item["id"],
        "| prerequisites:",
        len(item["prerequisites"]),
    )

print()
print("Static evidence nodes:", counts["STATIC_SUPPORTED"])
print("Open verification nodes:", counts["OPEN"])
print("Not-authorized nodes:", counts["NOT_AUTHORIZED"])

require(
    counts["OPEN"] > 0,
    "Reconstruction dependencies unexpectedly all closed",
)
require(
    counts["NOT_AUTHORIZED"] == 3,
    "Runtime authorization ledger unexpectedly changed",
)
require(
    by_id["live_libero_rollout"]["status"]
    == "NOT_AUTHORIZED",
    "LIBERO rollout gate incorrectly promoted",
)

print("PASS: dependency graph complete and acyclic")
print("PASS: supported static evidence distinguished from runtime")
print("PASS: unresolved reconstruction prerequisites retained")
print("PASS: LIBERO rollout and training not authorized")


section("6. SYNTHESIZE CURRENT READINESS DECISION")

decision = {
    "static_provenance_audit": "COMPLETED",
    "historical_task_identity": "UNVERIFIED",
    "historical_libero_source_identity": "UNVERIFIED",
    "dynamic_evaluation_input_safety": "UNVERIFIED",
    "coordinate_frame_equivalence": "UNVERIFIED",
    "runtime_region_semantics": "UNVERIFIED",
    "recorded_initialization_parity": "UNVERIFIED",
    "controller_action_compatibility": "UNVERIFIED",
    "global_policy_input_enforcement": "UNVERIFIED",
    "global_adapter_enforcement": "UNVERIFIED",
    "non_oracle_reasoning_generator": "UNVERIFIED",
    "simulator_reconstruction": "UNVERIFIED",
    "libero_rollout": "NOT_AUTHORIZED",
    "runtime_action_adapter": "NOT_AUTHORIZED",
    "adapter_conditioning": "DENIED",
    "training_readiness": False,
    "optimizer_steps": 0,
    "G5": "UNVERIFIED",
    "G6": "UNVERIFIED",
    "G7": "UNVERIFIED",
    "overall": "NOT_READY_FOR_RUNTIME_AUTHORIZATION",
}

require(
    decision["overall"]
    == "NOT_READY_FOR_RUNTIME_AUTHORIZATION",
    "Unsafe readiness conclusion",
)

for key, value in decision.items():
    print(key + ":", value)

print("PASS: no gate promotion")
print("PASS: no runtime authorization issued")


section("7. SAVE STRUCTURED BLOCK 4J EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "reconstruction_dependency_and_evidence_audit",
    "status":
        "STATIC_RECONSTRUCTION_DEPENDENCY_AUDIT_COMPLETED",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "prior_block4i_verified": True,
    "committed_evidence_manifest": manifest,
    "committed_block_count": 9,
    "bddl_sha256": BDDL_HASH,
    "embedded_xml_sha256": XML_HASH,
    "original_hdf5_opened": False,
    "source_root": str(source_root),
    "source_sha256": source_hashes,
    "source_fingerprints_verified": True,
    "static_naming_controls_passed": 8,
    "static_region_site_name_matches": 16,
    "static_raw_xy_geometry_matches": 11,
    "reference_frame_ledger_stages": 7,
    "static_ast_call_edges_found": 5,
    "dynamic_evaluation_references": 2,
    "dependency_graph": dependencies,
    "dependency_graph_acyclic": True,
    "dependency_status_counts": dict(counts),
    "readiness_decision": decision,
    "historical_libero_source_identity_verified": False,
    "historical_bddl_identity_verified": False,
    "dynamic_evaluation_input_safety_verified": False,
    "coordinate_frame_equivalence_verified": False,
    "runtime_region_semantics_verified": False,
    "runtime_initialization_parity_verified": False,
    "controller_action_compatibility_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "libero_runtime_modules_imported": False,
    "simulator_model_loaded": False,
    "simulator_environment_created": False,
    "simulator_actions_executed": False,
    "policy_inference_executed": False,
    "original_observation_values_read": False,
    "original_state_values_read": False,
    "original_init_state_values_read": False,
    "expert_action_values_read": False,
    "dynamic_evaluation_executed": False,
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

print("PASS: Block 4J structured evidence saved")
print("PASS: exactly two untracked research artifacts")
print("PASS: prior committed research unchanged")
print("PASS: original demonstration HDF5 not opened")
print("PASS: no LIBERO/MuJoCo runtime execution")
print("PASS: no expert action or observation values read")
print("PASS: no policy inference, optimizer or training")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: LIBERO rollout NOT AUTHORIZED")
print("PASS: adapter conditioning DENIED")
print("PASS: commit and push deferred for review")

section("DAY 39 BLOCK 4J DEPENDENCY AUDIT COMPLETE")
