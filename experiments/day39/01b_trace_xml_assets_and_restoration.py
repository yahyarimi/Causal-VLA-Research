"""Day 39 Block 1B — offline XML asset and state-restoration audit.

Read embedded model XML from the original demonstration.
Inspect external asset references and installed simulator source
without importing or running a simulator.

No expert actions, observation values, model inference,
adapter activation, optimizer or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from collections import defaultdict
import ast
import json
import os
import subprocess
import xml.etree.ElementTree as ET

import h5py

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
HOME = Path.home()

BASELINE = "c7f4bae"

SCRIPT = (
    "experiments/day39/"
    "01b_trace_xml_assets_and_restoration.py"
)

OUTPUT = (
    "outputs/day39/"
    "01b_xml_assets_and_restoration.json"
)

PREVIOUS_SCRIPT = (
    "experiments/day39/"
    "01_audit_recorded_reconstruction_payload.py"
)

PREVIOUS_OUTPUT = (
    "outputs/day39/"
    "01_recorded_reconstruction_payload_audit.json"
)

LIBERO = THESIS / "third_party/LIBERO"

ROBOSUITE = (
    HOME /
    "miniconda3/envs/causal_vla/"
    "lib/python3.10/site-packages/robosuite"
)

ASSET_ROOTS = [
    LIBERO / "libero/libero/assets",
    ROBOSUITE / "models/assets",
]

SOURCE_ROOTS = [
    LIBERO / "libero",
    LIBERO / "scripts",
    ROBOSUITE / "environments",
    ROBOSUITE / "utils",
    ROBOSUITE / "robots",
]

SOURCE_MARKERS = (
    "set_state_from_flattened",
    "reset_from_xml_string",
    'attrs["init_state"]',
    "attrs['init_state']",
    'attrs["model_file"]',
    "attrs['model_file']",
    "init_state",
    "model_file",
)

EXTERNAL_TAGS = {
    "mesh",
    "texture",
    "hfield",
    "skin",
    "include",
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
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def read_json(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(data):
    return sha256(data).hexdigest()


section("DAY 39 BLOCK 1B — XML ASSET AND RESTORATION AUDIT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 38 closing commit",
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
        "?? " + PREVIOUS_SCRIPT,
        "?? " + PREVIOUS_OUTPUT,
        "?? " + SCRIPT,
    },
    "Unexpected working tree: " + repr(sorted(status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

previous = read_json(PREVIOUS_OUTPUT)

require(
    previous["status"]
    == "RECORDED_INITIALIZATION_PAYLOAD_AUDITED",
    "Day 39 Block 1A incomplete",
)

require(
    previous["baseline_commit"] == BASELINE,
    "Unexpected research baseline",
)

require(
    previous["initial_state"]["shape"] == [92],
    "Initial-state shape changed",
)

require(
    previous["initial_state"]["all_values_finite"] is True,
    "Initial-state integrity not verified",
)

require(
    previous["embedded_model"]["xml_parse_successful"] is True,
    "Previous XML inspection did not pass",
)

require(
    previous["optimizer_steps"] == 0
    and previous["adapter_conditioning_authorized"] is False,
    "Scientific restrictions changed",
)

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: closing Git commit verified")
print("PASS: GitHub synchronized")
print("PASS: Day 39 Block 1A evidence verified")
print("PASS: exact untracked artifact scope")
print("PASS: scientific restrictions maintained")


section("1. RE-READ ORIGINAL EMBEDDED XML")

hdf5_path = Path(previous["original_hdf5_path"])

require(
    hdf5_path.is_file(),
    "Original HDF5 unavailable",
)

with h5py.File(hdf5_path, "r") as handle:
    episode = handle["data/demo_0"]

    model_value = episode.attrs["model_file"]

    if isinstance(model_value, bytes):
        model_bytes = model_value
    elif isinstance(model_value, str):
        model_bytes = model_value.encode("utf-8")
    else:
        raise TypeError(
            "Unexpected model_file attribute type: "
            + type(model_value).__name__
        )

require(
    fingerprint(model_bytes)
    == previous["embedded_model"]["sha256"],
    "Embedded XML fingerprint mismatch",
)

xml_root = ET.fromstring(model_bytes)

require(
    xml_root.tag == "mujoco",
    "Unexpected MuJoCo XML root",
)

compiler = xml_root.find("compiler")

compiler_attributes = (
    dict(compiler.attrib)
    if compiler is not None
    else {}
)

print("PASS: original embedded model XML unchanged")
print("Embedded model bytes:", len(model_bytes))
print("XML model name:", xml_root.attrib.get("model"))
print("Compiler attributes:", compiler_attributes)


section("2. ENUMERATE EXTERNAL MODEL ASSET REFERENCES")

references = []

for element in xml_root.iter():
    if element.tag not in EXTERNAL_TAGS:
        continue

    file_value = element.attrib.get("file")

    if not file_value:
        continue

    references.append({
        "tag": element.tag,
        "file": file_value,
        "basename": Path(file_value).name,
    })

tag_counts = {}

for item in references:
    tag_counts[item["tag"]] = (
        tag_counts.get(item["tag"], 0) + 1
    )

print("External file references:", len(references))
print("Reference counts by XML tag:", tag_counts)

for item in references[:12]:
    print(
        f"  {item['tag']}: {item['file']}"
    )

print(
    "NOTE: references in XML do not establish "
    "that asset paths resolve at simulator runtime."
)


section("3. INSPECT LOCAL ASSET DIRECTORIES")

asset_inventory = []

basename_index = defaultdict(list)
indexed_files = 0

for root in ASSET_ROOTS:
    record = {
        "path": str(root),
        "exists": root.is_dir(),
        "files_indexed": 0,
    }

    if root.is_dir():
        for directory, _, names in os.walk(
            root,
            followlinks=False,
        ):
            for name in names:
                path = Path(directory) / name

                if not path.is_file():
                    continue

                basename_index[name].append(
                    str(path.resolve())
                )

                record["files_indexed"] += 1
                indexed_files += 1

    asset_inventory.append(record)

    print("\nAsset root:", root)
    print("Exists:", record["exists"])
    print("Files indexed:", record["files_indexed"])

print("\nTotal locally indexed asset files:", indexed_files)


section("4. CLASSIFY STATIC ASSET PATH CANDIDATES")

root_candidates = [
    hdf5_path.parent,
    LIBERO,
    LIBERO / "libero",
    LIBERO / "libero/libero",
    ROBOSUITE,
    ROBOSUITE / "models",
    *ASSET_ROOTS,
]

resolved_references = []
direct_hits = 0
basename_only = 0
not_found = 0
ambiguous = 0

for item in references:
    raw = Path(item["file"])
    directory = ""

    if item["tag"] == "mesh":
        directory = compiler_attributes.get("meshdir", "")
    elif item["tag"] == "texture":
        directory = compiler_attributes.get("texturedir", "")

    candidates = []

    if raw.is_absolute():
        candidates.append(raw)
    else:
        for root in root_candidates:
            candidates.append(root / raw)

            if directory:
                compiler_dir = Path(directory)

                if compiler_dir.is_absolute():
                    candidates.append(compiler_dir / raw)
                else:
                    candidates.append(root / compiler_dir / raw)

    direct_matches = sorted({
        str(path.resolve())
        for path in candidates
        if path.is_file()
    })

    basename_matches = sorted(set(
        basename_index.get(item["basename"], [])
    ))

    if direct_matches:
        classification = "CANDIDATE_PATH_EXISTS"
        direct_hits += 1
    elif len(basename_matches) == 1:
        classification = "BASENAME_ONLY_MATCH"
        basename_only += 1
    elif len(basename_matches) > 1:
        classification = "AMBIGUOUS_BASENAME_MATCH"
        ambiguous += 1
    else:
        classification = "NOT_LOCATED"
        not_found += 1

    resolved_references.append({
        **item,
        "compiler_directory": directory,
        "classification": classification,
        "direct_path_candidates_found": direct_matches[:15],
        "basename_candidates_found": basename_matches[:15],
        "full_basename_candidate_count": len(basename_matches),
        "runtime_asset_resolution_verified": False,
    })

print("Candidate direct paths found:", direct_hits)
print("Basename-only matches:", basename_only)
print("Ambiguous basename matches:", ambiguous)
print("References not located:", not_found)

print("\nRepresentative unresolved references:")

unresolved = [
    item for item in resolved_references
    if item["classification"] != "CANDIDATE_PATH_EXISTS"
]

for item in unresolved[:15]:
    print(
        f"  {item['tag']}: {item['file']}"
    )
    print("    Status:", item["classification"])
    if item["basename_candidates_found"]:
        print(
            "    Example candidate:",
            item["basename_candidates_found"][0],
        )

print(
    "\nIMPORTANT: a basename match is not proof "
    "of asset identity or correct XML path resolution."
)


section("5. TRACE ORIGINAL STATE-RESTORATION SOURCE")

source_matches = []
scanned_files = 0

for source_root in SOURCE_ROOTS:
    if not source_root.is_dir():
        continue

    for path in source_root.rglob("*.py"):
        if not path.is_file():
            continue

        if path.stat().st_size > 300000:
            continue

        scanned_files += 1

        lines = path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()

        indices = [
            i for i, line in enumerate(lines)
            if any(
                marker in line.lower()
                for marker in SOURCE_MARKERS
            )
        ]

        if not indices:
            continue

        excerpts = []

        for index in indices[:8]:
            start = max(0, index - 4)
            end = min(len(lines), index + 6)

            excerpts.append(
                "\n".join(
                    f"{j + 1}: {lines[j]}"
                    for j in range(start, end)
                )
            )

        source_matches.append({
            "path": str(path),
            "sha256": fingerprint(path.read_bytes()),
            "match_count": len(indices),
            "matching_lines": [
                i + 1 for i in indices
            ],
            "excerpts": excerpts,
        })

source_matches.sort(
    key=lambda item: (
        -item["match_count"],
        item["path"],
    )
)

print("Python source files inspected:", scanned_files)
print("Files referencing restoration concepts:",
      len(source_matches))

for item in source_matches[:12]:
    print("\nSOURCE:", item["path"])
    print("Matching lines:", item["match_count"])

    for excerpt in item["excerpts"][:3]:
        print("---")
        print(excerpt[:1400])

print(
    "\nLIMITATION: source references alone do not "
    "establish compatibility with the recorded 92D state."
)


section("6. DEFINE NEXT RECONSTRUCTION QUESTIONS")

questions = [
    "Are all embedded model asset references available "
    "with correct paths and content?",
    "Can the installed MuJoCo dependency parse and "
    "load the full recorded model?",
    "Which simulator state fields correspond to the "
    "recorded 92-element initialization array?",
    "Can that state be restored into the original "
    "model without changing task semantics?",
    "Is the locally available BDDL equivalent to "
    "the alternate recorded environment reference?",
]

for index, question in enumerate(questions, 1):
    print(f"Q{index}: {question}")

print("\nEmbedded XML syntax: VERIFIED")
print("Original model XML integrity: VERIFIED")
print("Asset filename candidates: INSPECTED")
print("Runtime asset resolution: UNVERIFIED")
print("State restoration source: INSPECTED")
print("92D initialization semantics: UNVERIFIED")
print("Exact environment reconstruction: UNVERIFIED")
print("BDDL equivalence: UNVERIFIED")
print("Live rollout: NOT AUTHORIZED")
print("Runtime action adapter: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("7. SAVE STRUCTURED BLOCK 1B EVIDENCE")

record = {
    "research_day": 39,
    "block": 1,
    "substep": "embedded_xml_asset_and_state_restoration_trace",
    "baseline_commit": BASELINE,
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status":
        "XML_ASSET_AND_RESTORATION_STATIC_TRACE_COMPLETED",
    "previous_payload_audit_verified": True,
    "original_hdf5_path": str(hdf5_path),
    "embedded_xml_sha256": fingerprint(model_bytes),
    "xml_model_name": xml_root.attrib.get("model"),
    "xml_compiler_attributes": compiler_attributes,
    "external_file_reference_count": len(references),
    "external_file_reference_types": tag_counts,
    "asset_roots": asset_inventory,
    "static_asset_candidate_records": resolved_references,
    "static_direct_path_matches": direct_hits,
    "static_basename_only_matches": basename_only,
    "static_ambiguous_matches": ambiguous,
    "static_references_not_found": not_found,
    "state_restoration_source_inspections": source_matches,
    "source_files_scanned": scanned_files,
    "next_reconstruction_questions": questions,
    "model_xml_content_saved": False,
    "model_xml_contents_printed": False,
    "initial_state_values_read_this_step": False,
    "expert_action_values_read": False,
    "observation_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_imported": False,
    "simulator_actions_executed": False,
    "xml_runtime_loading_verified": False,
    "runtime_asset_resolution_verified": False,
    "initial_state_semantics_verified": False,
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
    "x",
    encoding="utf-8",
) as stream:
    json.dump(record, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + PREVIOUS_SCRIPT,
        "?? " + PREVIOUS_OUTPUT,
        "?? " + SCRIPT,
        "?? " + OUTPUT,
    },
    "Unexpected repository changes after audit",
)

print("PASS: Day 39 Block 1B evidence saved")
print("PASS: prior experiment evidence preserved")
print("PASS: no expert actions or observation values read")
print("PASS: no model weights or inference")
print("PASS: no simulator import, load or action execution")
print("PASS: no optimizer or training")
print("PASS: adapter conditioning remains DENIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: Git baseline unchanged")

section("DAY 39 BLOCK 1B SOURCE AUDIT COMPLETE")
