"""Day 39 Block 1C — exact relative-path asset provenance audit.

Compare legacy XML asset references with installed asset trees.
No path rewriting, asset copying, simulator import, XML loading
in MuJoCo, expert actions, inference, adapter or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from collections import Counter, defaultdict
import ast
import json
import posixpath
import subprocess
import xml.etree.ElementTree as ET

import h5py

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
HOME = Path.home()
BASELINE = "c7f4bae"

SCRIPT = "experiments/day39/01c_verify_asset_relative_paths.py"
OUTPUT = "outputs/day39/01c_asset_relative_path_audit.json"

PREVIOUS = {
    "experiments/day39/01_audit_recorded_reconstruction_payload.py",
    "outputs/day39/01_recorded_reconstruction_payload_audit.json",
    "experiments/day39/01b_trace_xml_assets_and_restoration.py",
    "outputs/day39/01b_xml_assets_and_restoration.json",
}

LIBERO_ASSETS = (
    THESIS / "third_party/LIBERO/libero/libero/assets"
)

ROBOSUITE_ASSETS = (
    HOME /
    "miniconda3/envs/causal_vla/"
    "lib/python3.10/site-packages/robosuite/models/assets"
)

ASSET_ROOTS = {
    "chiliocosm": LIBERO_ASSETS,
    "robosuite": ROBOSUITE_ASSETS,
}

LEGACY_MARKERS = {
    "chiliocosm": "/chiliocosm/assets/",
    "robosuite": "/robosuite/models/assets/",
}

EXTERNAL_TAGS = {"mesh", "texture", "hfield", "skin", "include"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def git_status():
    return set(
        git("status", "--porcelain", "--untracked-files=all")
        .splitlines()
    )


def load(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def sha_file(path):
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


section("DAY 39 BLOCK 1C — EXACT ASSET PATH AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Git baseline",
)

require(
    git("branch", "--show-current") == "main",
    "Unexpected branch",
)

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "GitHub synchronization mismatch",
)

require(
    git_status()
    == {"?? " + p for p in PREVIOUS | {SCRIPT}},
    "Unexpected working tree: " + repr(sorted(git_status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

payload = load(
    "outputs/day39/01_recorded_reconstruction_payload_audit.json"
)

prior = load(
    "outputs/day39/01b_xml_assets_and_restoration.json"
)

require(
    payload["status"]
    == "RECORDED_INITIALIZATION_PAYLOAD_AUDITED",
    "Block 1A evidence incomplete",
)

require(
    prior["status"]
    == "XML_ASSET_AND_RESTORATION_STATIC_TRACE_COMPLETED",
    "Block 1B evidence incomplete",
)

require(
    prior["baseline_commit"] == BASELINE,
    "Unexpected previous baseline",
)

require(
    prior["external_file_reference_count"] == 93,
    "Recorded XML reference count changed",
)

require(
    prior["static_direct_path_matches"] == 0,
    "Prior direct-path finding changed",
)

require(
    prior["optimizer_steps"] == 0
    and prior["adapter_conditioning_authorized"] is False,
    "Scientific restrictions changed",
)

for gate in ("G5", "G6", "G7"):
    require(
        prior["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: Day 38 closing commit verified")
print("PASS: Block 1A and 1B evidence verified")
print("PASS: exact artifact scope")
print("PASS: scientific restrictions preserved")


section("1. RE-READ FINGERPRINTED ORIGINAL XML")

hdf5_path = Path(payload["original_hdf5_path"])

require(
    hdf5_path.is_file(),
    "Original demonstration unavailable",
)

with h5py.File(hdf5_path, "r") as handle:
    value = handle["data/demo_0"].attrs["model_file"]

    if isinstance(value, bytes):
        model_bytes = value
    elif isinstance(value, str):
        model_bytes = value.encode("utf-8")
    else:
        raise TypeError(
            "Unexpected model_file type: "
            + type(value).__name__
        )

require(
    sha256(model_bytes).hexdigest()
    == payload["embedded_model"]["sha256"]
    == prior["embedded_xml_sha256"],
    "Recorded XML fingerprint mismatch",
)

xml_root = ET.fromstring(model_bytes)

require(
    xml_root.tag == "mujoco",
    "Unexpected XML root",
)

references = [
    {
        "tag": element.tag,
        "file": element.attrib["file"],
    }
    for element in xml_root.iter()
    if element.tag in EXTERNAL_TAGS
    and element.attrib.get("file")
]

require(
    len(references) == 93,
    "Unexpected external asset count",
)

print("PASS: recorded XML SHA256 unchanged")
print("PASS: 93 original external file references")
print("PASS: no model XML modifications")


section("2. VERIFY INSTALLED ASSET ROOTS")

for label, root in ASSET_ROOTS.items():
    require(
        root.is_dir(),
        "Asset root missing: " + str(root),
    )

    print(label + ":", root)

print("PASS: LIBERO and robosuite asset roots available")


section("3. VERIFY FULL RELATIVE-PATH CANDIDATES")

results = []
counts = Counter()
unique_targets = defaultdict(list)
unmatched_examples = []

for index, item in enumerate(references):
    raw = item["file"]

    # Normalize legacy POSIX path segments such as
    # scenes/../textures without using or changing
    # any current filesystem path.
    normalized = posixpath.normpath(raw)

    matched_family = None
    relative = None

    for family, marker in LEGACY_MARKERS.items():
        if marker in normalized:
            matched_family = family
            relative = normalized.split(marker, 1)[1]
            break

    if matched_family is None:
        classification = "UNRECOGNIZED_LEGACY_PREFIX"
        candidates = []
    else:
        relative_path = Path(relative)

        safe_relative = (
            bool(relative)
            and not relative_path.is_absolute()
            and ".." not in relative_path.parts
        )

        if not safe_relative:
            classification = "UNSAFE_RELATIVE_PATH"
            candidates = []
        else:
            candidate = (
                ASSET_ROOTS[matched_family] / relative_path
            )

            # Candidate identity is based on the complete
            # relative suffix, not only the basename.
            if candidate.is_file():
                classification = "EXACT_RELATIVE_PATH_EXISTS"
                candidates = [{
                    "path": str(candidate),
                    "sha256": sha_file(candidate),
                    "size_bytes": candidate.stat().st_size,
                }]
                unique_targets[str(candidate)].append(index)
            else:
                classification = "RELATIVE_PATH_NOT_FOUND"
                candidates = []

    counts[classification] += 1

    record = {
        "reference_index": index,
        "tag": item["tag"],
        "original_reference": raw,
        "normalized_reference": normalized,
        "legacy_asset_family": matched_family,
        "relative_asset_path": relative,
        "classification": classification,
        "candidate_matches": candidates,
        "content_identity_with_original_verified": False,
        "runtime_asset_resolution_verified": False,
    }

    results.append(record)

    if not candidates and len(unmatched_examples) < 16:
        unmatched_examples.append(record)

print("Exact relative-path candidates:",
      counts["EXACT_RELATIVE_PATH_EXISTS"])

print("Missing exact relative paths:",
      counts["RELATIVE_PATH_NOT_FOUND"])

print("Unrecognized legacy prefixes:",
      counts["UNRECOGNIZED_LEGACY_PREFIX"])

print("Unsafe relative paths:",
      counts["UNSAFE_RELATIVE_PATH"])

require(
    sum(counts.values()) == len(references),
    "Asset classification count mismatch",
)

for record in unmatched_examples:
    print("\nUNRESOLVED:", record["tag"])
    print(" Legacy:", record["original_reference"])
    print(" Relative:", record["relative_asset_path"])
    print(" Status:", record["classification"])

print(
    "\nNOTE: an exact relative-path match does not prove "
    "the installed asset is byte-identical to the "
    "original author's asset."
)


section("4. CHECK REPEATED AND DIVERGENT ASSET REFERENCES")

repeat_groups = {
    path: indices
    for path, indices in unique_targets.items()
    if len(indices) > 1
}

print(
    "Unique matched local files:",
    len(unique_targets),
)

print(
    "Matched local files referenced multiple times:",
    len(repeat_groups),
)

for path, indices in list(
    sorted(repeat_groups.items())
)[:8]:
    print(
        f"  {Path(path).name}: "
        f"{len(indices)} references"
    )

family_counts = Counter(
    record["legacy_asset_family"]
    for record in results
)

print("\nReference counts by legacy asset family:")

for family, count in sorted(
    family_counts.items(),
    key=lambda item: str(item[0]),
):
    print(" ", family, count)

print(
    "\nIMPORTANT: XML path rewriting and asset "
    "substitution remain unauthorized."
)


section("5. PRESERVE RECONSTRUCTION LIMITATIONS")

print("Recorded XML syntax: VERIFIED")
print("Embedded XML fingerprint: VERIFIED")
print("Exact relative-path candidates: AUDITED")
print("Original asset content identity: UNVERIFIED")
print("MuJoCo asset loading: NOT ATTEMPTED")
print("Recorded state semantics: UNVERIFIED")
print("BDDL equivalence: UNVERIFIED")
print("Runtime environment reconstruction: UNVERIFIED")
print("Simulator action execution: NONE")
print("Action adapter authorization: DENIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED RECONSTRUCTION EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 1,
    "substep": "exact_relative_path_asset_provenance",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "EXACT_RELATIVE_ASSET_PATH_AUDIT_COMPLETED",
    "previous_xml_asset_audit_verified": True,
    "original_hdf5_path": str(hdf5_path),
    "embedded_model_xml_sha256":
        sha256(model_bytes).hexdigest(),
    "asset_roots": {
        label: str(root)
        for label, root in ASSET_ROOTS.items()
    },
    "legacy_path_markers": LEGACY_MARKERS,
    "total_external_references": len(references),
    "classification_counts": dict(counts),
    "asset_reference_records": results,
    "unique_exact_relative_path_matches": len(unique_targets),
    "repeated_exact_relative_path_targets":
        len(repeat_groups),
    "raw_xml_saved_to_repo": False,
    "xml_rewritten": False,
    "assets_copied_or_modified": False,
    "original_asset_content_identity_verified": False,
    "mujoco_model_loaded": False,
    "simulator_imported": False,
    "simulator_actions_executed": False,
    "initial_state_values_read_this_step": False,
    "expert_action_values_read": False,
    "observation_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "initial_state_restoration_verified": False,
    "bddl_task_equivalence_verified": False,
    "original_environment_reconstruction_verified": False,
    "controller_runtime_compatibility_verified": False,
    "model_to_controller_calibration_verified": False,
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

with (ROOT / OUTPUT).open(
    "x", encoding="utf-8"
) as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    git_status()
    == {"?? " + p for p in PREVIOUS | {SCRIPT, OUTPUT}},
    "Unexpected repository changes after audit",
)

print("PASS: relative-path evidence saved")
print("PASS: original XML and assets unchanged")
print("PASS: no dataset observation or expert actions read")
print("PASS: no model or simulator execution")
print("PASS: no XML rewriting or file copying")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 39 BLOCK 1C — ASSET PATH AUDIT COMPLETE")
