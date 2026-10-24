"""Day 39 Block 1D — simulator-state provenance and asset integrity.

Static verification only:
- Recheck 93 previously fingerprinted local asset paths
- Inspect recorded episode dataset schemas, not values
- Trace source-level state collection/restoration methods

No simulator import, XML rewriting, model loading,
expert action values, inference, adapter or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from collections import Counter
import ast
import json
import subprocess

import h5py

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
HOME = Path.home()
BASELINE = "c7f4bae"

SCRIPT = (
    "experiments/day39/"
    "01d_audit_state_dataset_provenance.py"
)
OUTPUT = (
    "outputs/day39/"
    "01d_state_dataset_provenance.json"
)

STEPS = {
    "01_audit_recorded_reconstruction_payload":
        "01_recorded_reconstruction_payload_audit",
    "01b_trace_xml_assets_and_restoration":
        "01b_xml_assets_and_restoration",
    "01c_verify_asset_relative_paths":
        "01c_asset_relative_path_audit",
}

SOURCES = {
    "libero_dataset_creation":
        THESIS / "third_party/LIBERO/scripts/create_dataset.py",
    "libero_demonstration_collection":
        THESIS / "third_party/LIBERO/scripts/collect_demonstration.py",
    "libero_environment_wrapper":
        THESIS / "third_party/LIBERO/libero/libero/envs/env_wrapper.py",
    "libero_vector_environment":
        THESIS / "third_party/LIBERO/libero/libero/envs/venv.py",
    "robosuite_camera_replay":
        HOME / "miniconda3/envs/causal_vla/"
        "lib/python3.10/site-packages/"
        "robosuite/utils/camera_utils.py",
}

MARKERS = (
    "set_state_from_flattened",
    "get_state().flatten",
    "get_state().flatten()",
    "reset_from_xml_string",
    "init_state",
    '["states"]',
    "['states']",
    '"states"',
    "'states'",
    "model_file",
    "sim.forward()",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def status():
    return set(
        git(
            "status", "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    )


def read_json(path):
    require(path.is_file(), "Missing file: " + str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 39 BLOCK 1D — STATE PROVENANCE AUDIT")

existing = set()

for script_name, output_name in STEPS.items():
    existing.add(f"experiments/day39/{script_name}.py")
    existing.add(f"outputs/day39/{output_name}.json")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected research baseline",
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
    status() == {
        "?? " + p for p in existing | {SCRIPT}
    },
    "Unexpected working tree: " + repr(sorted(status())),
)
require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

a = read_json(
    ROOT / "outputs/day39/"
    "01_recorded_reconstruction_payload_audit.json"
)
b = read_json(
    ROOT / "outputs/day39/"
    "01b_xml_assets_and_restoration.json"
)
c = read_json(
    ROOT / "outputs/day39/"
    "01c_asset_relative_path_audit.json"
)

require(
    a["status"]
    == "RECORDED_INITIALIZATION_PAYLOAD_AUDITED",
    "Block 1A incomplete",
)
require(
    b["status"]
    == "XML_ASSET_AND_RESTORATION_STATIC_TRACE_COMPLETED",
    "Block 1B incomplete",
)
require(
    c["status"]
    == "EXACT_RELATIVE_ASSET_PATH_AUDIT_COMPLETED",
    "Block 1C incomplete",
)
require(
    all(
        record["baseline_commit"] == BASELINE
        for record in (a, b, c)
    ),
    "Evidence baseline mismatch",
)
require(
    all(
        record["optimizer_steps"] == 0
        and record["adapter_conditioning_authorized"] is False
        for record in (a, b, c)
    ),
    "Scientific restrictions changed",
)
require(
    all(
        record["gates"][gate] == "UNVERIFIED"
        for record in (a, b, c)
        for gate in ("G5", "G6", "G7")
    ),
    "Scientific gate unexpectedly promoted",
)

print("PASS: Day 38 closing commit verified")
print("PASS: GitHub synchronized")
print("PASS: Blocks 1A, 1B and 1C evidence verified")
print("PASS: exact artifact scope")
print("PASS: scientific restrictions preserved")


section("1. REVERIFY ALL 93 MATCHED ASSET FILES")

refs = c["asset_reference_records"]
roots = {
    family: Path(path).resolve()
    for family, path in c["asset_roots"].items()
}

require(
    len(refs) == 93,
    "Unexpected reference count",
)
require(
    c["classification_counts"]
    ["EXACT_RELATIVE_PATH_EXISTS"] == 93,
    "Expected 93 relative-path matches",
)

file_records = {}
family_counts = Counter()
reference_counts = Counter()

for ref in refs:
    require(
        ref["classification"]
        == "EXACT_RELATIVE_PATH_EXISTS",
        "Unexpected unresolved reference",
    )

    matches = ref["candidate_matches"]

    require(
        len(matches) == 1,
        "Expected one path per recorded reference",
    )

    match = matches[0]
    path = Path(match["path"]).resolve()
    family = ref["legacy_asset_family"]

    require(
        family in roots,
        "Unknown asset family",
    )
    require(
        path.is_relative_to(roots[family]),
        "Asset escaped expected root",
    )
    require(
        path.is_file(),
        "Matched asset disappeared: " + str(path),
    )

    size = path.stat().st_size
    digest = file_hash(path)

    require(
        size == match["size_bytes"],
        "Asset size changed: " + str(path),
    )
    require(
        digest == match["sha256"],
        "Asset fingerprint changed: " + str(path),
    )

    identity = str(path)
    family_counts[family] += 1
    reference_counts[identity] += 1

    if identity not in file_records:
        file_records[identity] = {
            "path": identity,
            "family": family,
            "size_bytes": size,
            "sha256": digest,
        }

require(
    len(file_records) == 88,
    "Unexpected count of unique matched files",
)

require(
    sum(family_counts.values()) == 93,
    "Unexpected family-reference total",
)

print("PASS: all 93 references still match saved fingerprints")
print("PASS: 88 unique asset files unchanged")
print("Reference counts:", dict(family_counts))
print(
    "Files referenced more than once:",
    sum(count > 1 for count in reference_counts.values()),
)
print(
    "LIMITATION: historical original-asset byte identity "
    "remains unverified."
)


section("2. INSPECT ORIGINAL EPISODE DATASET SCHEMAS")

hdf5_path = Path(a["original_hdf5_path"])

require(
    hdf5_path.is_file(),
    "Original demonstration missing",
)

datasets = {}
episode_attributes = {}

with h5py.File(hdf5_path, "r") as handle:
    require(
        "data/demo_0" in handle,
        "Recorded episode unavailable",
    )

    episode = handle["data/demo_0"]

    def inspect_group(group, prefix="", depth=0):
        if depth > 3:
            return

        for name in sorted(group.keys()):
            item = group[name]
            key = prefix + name

            if isinstance(item, h5py.Dataset):
                datasets[key] = {
                    "shape": list(item.shape),
                    "dtype": str(item.dtype),
                    "compression": item.compression,
                    "values_read": False,
                }
            elif isinstance(item, h5py.Group):
                inspect_group(
                    item, key + "/", depth + 1
                )

    inspect_group(episode)

    for name in sorted(episode.attrs.keys()):
        descriptor = episode.attrs.get_id(name)
        episode_attributes[name] = {
            "shape": list(descriptor.shape),
            "dtype": str(descriptor.dtype),
            "content_read": False,
        }

require(
    "actions" in datasets
    and datasets["actions"]["shape"] == [98, 7],
    "Expert action dataset schema changed",
)

init_shape = a["initial_state"]["shape"]

require(
    init_shape == [92],
    "Recorded initialization dimensions changed",
)

state_candidates = {
    name: details
    for name, details in datasets.items()
    if name == "states"
    or name.endswith("/states")
    or name == "sim_states"
    or name.endswith("/sim_states")
}

compatible_state_schemas = [
    name
    for name, details in state_candidates.items()
    if details["shape"]
    and details["shape"][-1] == 92
]

print("Recorded episode datasets:")

for name, details in sorted(datasets.items()):
    print(
        f"  {name}: {details['shape']} "
        f"{details['dtype']}"
    )

print("\nRecorded attribute descriptors:")

for name, descriptor in episode_attributes.items():
    print(
        f"  {name}: "
        f"shape={descriptor['shape']}, "
        f"dtype={descriptor['dtype']}"
    )

print("\nInitialization shape:", init_shape)
print("Candidate simulator-state datasets:",
      list(state_candidates))

print(
    "Candidate datasets with final dimension 92:",
    compatible_state_schemas,
)

if compatible_state_schemas:
    print(
        "FINDING: a simulator-state dataset has a "
        "dimension matching the saved initialization."
    )
    print(
        "LIMITATION: equal dimensions do not prove "
        "matching state layout or value identity."
    )
else:
    print(
        "LIMITATION: no matching simulator-state "
        "dataset schema was established."
    )

print("PASS: episode datasets inspected without reading values")
print("PASS: expert action values not accessed")
print("PASS: no original simulator-state values read")


section("3. TRACE STATE COLLECTION AND RESTORATION SOURCE")

source_records = {}

for label, path in SOURCES.items():
    if not path.is_file():
        source_records[label] = {
            "available": False,
            "path": str(path),
        }
        print("SOURCE NOT FOUND:", label)
        continue

    content = path.read_text(
        encoding="utf-8",
        errors="replace",
    )
    lines = content.splitlines()
    ast.parse(content, filename=str(path))

    hits = [
        index
        for index, line in enumerate(lines)
        if any(
            marker in line.lower()
            for marker in MARKERS
        )
    ]

    excerpts = []

    for index in hits[:14]:
        start = max(0, index - 5)
        end = min(len(lines), index + 7)

        excerpts.append({
            "line": index + 1,
            "source": "\n".join(
                f"{i + 1}: {lines[i]}"
                for i in range(start, end)
            ),
        })

    source_records[label] = {
        "available": True,
        "path": str(path),
        "sha256": file_hash(path),
        "matching_lines": [i + 1 for i in hits],
        "excerpts": excerpts,
    }

    print("\nSOURCE:", label)
    print("References found:", len(hits))

    for excerpt in excerpts[:6]:
        print("---")
        print(excerpt["source"][:1600])

print(
    "\nLIMITATION: source-level restoration functions "
    "have not been executed."
)


section("4. PRESERVE SCIENTIFIC GATES")

print("Local asset integrity: VERIFIED AGAINST DAY 39 AUDIT")
print("Historical asset content identity: UNVERIFIED")
print("Recorded simulator-state schemas: INSPECTED")
print("Initialization state shape: [92]")
print("State-value correspondence: UNVERIFIED")
print("MuJoCo state layout: UNVERIFIED")
print("Runtime XML asset resolution: UNVERIFIED")
print("BDDL equivalence: UNVERIFIED")
print("Initial-state restoration: NOT PERFORMED")
print("Controller compatibility: UNVERIFIED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("5. SAVE STRUCTURED EVIDENCE")

record = {
    "research_day": 39,
    "block": 1,
    "substep": "asset_integrity_and_state_dataset_provenance",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "STATE_DATASET_AND_ASSET_INTEGRITY_AUDIT_COMPLETED",
    "prior_asset_relative_path_audit_verified": True,
    "total_asset_references_reverified": 93,
    "unique_asset_files_reverified": 88,
    "asset_reference_families": dict(family_counts),
    "local_asset_integrity_verified": True,
    "historical_original_asset_content_identity_verified": False,
    "original_hdf5_path": str(hdf5_path),
    "recorded_episode": "demo_0",
    "recorded_initial_state_shape": [92],
    "episode_dataset_schemas": datasets,
    "episode_attribute_descriptors": episode_attributes,
    "candidate_simulator_state_datasets": state_candidates,
    "state_datasets_with_matching_last_dimension":
        compatible_state_schemas,
    "state_source_inspections": source_records,
    "simulator_state_value_correspondence_verified": False,
    "simulator_state_layout_verified": False,
    "initial_state_restoration_verified": False,
    "original_environment_reconstruction_verified": False,
    "runtime_asset_resolution_verified": False,
    "bddl_task_equivalence_verified": False,
    "controller_runtime_compatibility_verified": False,
    "model_to_controller_calibration_verified": False,
    "asset_files_modified": False,
    "xml_rewritten": False,
    "original_hdf5_modified": False,
    "simulator_state_values_read": False,
    "expert_action_values_read": False,
    "observation_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
    "simulator_actions_executed": False,
    "action_adapter_authorized": False,
    "live_rollout_authorized": False,
    "libero_task_success_evaluated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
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

output_path = ROOT / OUTPUT

with output_path.open("x", encoding="utf-8") as stream:
    json.dump(record, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + p for p in existing | {SCRIPT, OUTPUT}
    },
    "Unexpected repository changes after audit",
)

print("PASS: Block 1D structured evidence saved")
print("PASS: all previous research artifacts unchanged")
print("PASS: no simulator-state or expert action values read")
print("PASS: no model or simulator execution")
print("PASS: no XML rewriting or asset modifications")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 39 BLOCK 1D AUDIT COMPLETE")
