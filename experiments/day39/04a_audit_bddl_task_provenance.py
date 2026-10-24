"""Day 39 Block 4A — read-only BDDL task provenance audit.

Inspect recorded HDF5 metadata, candidate BDDL files, and
task-reference consistency. Do not infer equivalence from names.

No states or action dataset values, simulator construction,
policy inference, action execution, adapter or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import os
import re
import subprocess
import sys

import h5py

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "1b6507c"

SCRIPT = "experiments/day39/04a_audit_bddl_task_provenance.py"
OUTPUT = "outputs/day39/04a_bddl_task_provenance.json"

DATASET = (
    ROOT.parent
    / "data/libero/datasets/libero_spatial/"
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_"
    "and_place_it_on_the_plate_demo.hdf5"
)

RECORDED_BDDL = (
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_"
    "and_place_it_on_the_plate.bddl"
)

ALTERNATE_BDDL = (
    "pick_the_akita_black_bowl_between_the_plate_and_the_"
    "ramekin_and_place_it_on_the_plate.bddl"
)

REFERENCES = {
    "recorded_name_candidate": RECORDED_BDDL,
    "alternate_prior_reference": ALTERNATE_BDDL,
}

SKIP_DIRS = {
    ".git", ".cache", "__pycache__", "node_modules",
    "checkpoints", "checkpoint", "datasets",
    "wandb", ".venv", "venv", "site-packages",
    "outputs", "logs", "models", "weights",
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


def fingerprint(data):
    return sha256(data).hexdigest()


def bounded_metadata(value):
    """Report only relevant small, non-sensitive metadata hints."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")

    if not isinstance(value, str):
        return {"type": type(value).__name__}

    encoded = value.encode("utf-8")

    result = {
        "type": "string",
        "byte_length": len(encoded),
        "sha256": fingerprint(encoded),
    }

    if len(encoded) <= 8192:
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            parsed = None

        if isinstance(parsed, dict):
            interesting = {
                "env_name", "env_type", "task_id",
                "task_name", "bddl_file_name",
                "bddl_file", "problem_name",
                "language_instruction",
            }

            def extract(obj, depth=0):
                if depth > 3:
                    return {}

                found = {}

                if not isinstance(obj, dict):
                    return found

                for key, val in obj.items():
                    if key in interesting and isinstance(
                        val, (str, int, float, bool)
                    ):
                        clean = str(val)

                        if len(clean) <= 400:
                            found[key] = clean

                    elif isinstance(val, dict):
                        nested = extract(val, depth + 1)

                        if nested:
                            found[key] = nested

                return found

            result["parsed_identity_hints"] = extract(parsed)

    return result


def discover_libero_package():
    """Locate package source without importing LIBERO."""
    prior_path = (
        ROOT /
        "outputs/day39/02d_synthetic_two_process_protocol.json"
    )
    prior = json.loads(prior_path.read_text(encoding="utf-8"))

    interpreter = Path(
        prior["interpreter_paths"]["causal_vla"]
    )

    code = (
        "import importlib.util,json;"
        "s=importlib.util.find_spec('libero');"
        "print(json.dumps({"
        "'origin':None if s is None else s.origin,"
        "'locations':[] if s is None else "
        "list(s.submodule_search_locations or [])"
        "}))"
    )

    proc = subprocess.run(
        [str(interpreter), "-I", "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        },
    )

    if proc.returncode != 0:
        return {
            "status": "SPEC_LOOKUP_UNAVAILABLE",
            "package_paths": [],
        }

    item = json.loads(proc.stdout)

    return {
        "status": (
            "PACKAGE_SPEC_FOUND"
            if item["locations"] else "PACKAGE_SPEC_NOT_FOUND"
        ),
        "package_paths": item["locations"],
    }


section("DAY 39 BLOCK 4A — BDDL PROVENANCE PREFLIGHT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 closing commit",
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
    git("status", "--porcelain", "--untracked-files=all")
    == "?? " + SCRIPT,
    "Unexpected research artifact scope",
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite existing evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8"),
    filename=SCRIPT,
)

closure = json.loads(
    (
        ROOT /
        "outputs/day39/03f_protocol_integrity_closure.json"
    ).read_text(encoding="utf-8")
)

require(
    closure["status"]
    == "DAY39_BLOCK3_SYNTHETIC_PROTOCOL_REVIEW_CLOSED",
    "Block 3 closure not verified",
)

require(
    closure["optimizer_steps"] == 0
    and closure["training_readiness"] is False
    and closure["live_rollout_authorized"] is False
    and closure["action_adapter_authorized"] is False,
    "Scientific restrictions changed",
)

require(
    all(
        closure["gates"][name] == "UNVERIFIED"
        for name in ("G5", "G6", "G7")
    ),
    "Research gate improperly promoted",
)

require(DATASET.is_file(), "Original LIBERO dataset missing")

print("PASS: Block 3 closing commit verified")
print("PASS: previous scientific closure evidence verified")
print("PASS: exact research artifact scope")
print("PASS: original dataset located")
print("PASS: no simulation or inference requested")


section("1. INSPECT ORIGINAL HDF5 METADATA ONLY")

dataset_metadata = {
    "path": str(DATASET),
    "root_attribute_names": [],
    "data_attribute_names": [],
    "demonstration_attribute_names": [],
    "selected_metadata_hints": {},
    "dataset_descriptors": {},
}

with h5py.File(DATASET, "r") as handle:
    dataset_metadata["root_attribute_names"] = sorted(
        handle.attrs.keys()
    )

    require("data" in handle, "Missing data group")
    group = handle["data"]

    dataset_metadata["data_attribute_names"] = sorted(
        group.attrs.keys()
    )

    require("demo_0" in group, "Missing demo_0")
    demo = group["demo_0"]

    dataset_metadata["demonstration_attribute_names"] = sorted(
        demo.attrs.keys()
    )

    for label, attrs in (
        ("root", handle.attrs),
        ("data", group.attrs),
        ("demo_0", demo.attrs),
    ):
        for name in attrs.keys():
            if name not in {
                "env_args",
                "problem_info",
                "bddl_file_name",
                "task_name",
                "language_instruction",
            }:
                continue

            attr_id = attrs.get_id(name)

            if attr_id.get_storage_size() > 16384:
                dataset_metadata["selected_metadata_hints"][
                    label + "/" + name
                ] = {
                    "status": "SKIPPED_OVERSIZED_ATTRIBUTE"
                }
                continue

            dataset_metadata["selected_metadata_hints"][
                label + "/" + name
            ] = bounded_metadata(attrs[name])

    for name in ("states", "init_state", "actions"):
        if name in demo and isinstance(
            demo[name], h5py.Dataset
        ):
            item = demo[name]

            dataset_metadata["dataset_descriptors"][name] = {
                "shape": list(item.shape),
                "dtype": str(item.dtype),
                "values_read": False,
            }

require(
    "states" in dataset_metadata["dataset_descriptors"],
    "Recorded states descriptor unavailable",
)

print("PASS: HDF5 opened read-only")
print("PASS: root, data and demo_0 metadata inspected")
print("PASS: states descriptor:",
      dataset_metadata["dataset_descriptors"]["states"]["shape"])
print("PASS: no states, init_state or actions values read")
print("PASS: embedded model or simulator not loaded")


section("2. IDENTIFY POSSIBLE BDDL SOURCE DIRECTORIES")

package = discover_libero_package()

roots = [
    ROOT.parent,
    Path.home() / "LIBERO",
    Path.home() / "libero",
    Path.home() / ".libero",
]

roots.extend(
    Path(item).parent
    for item in package["package_paths"]
)

unique_roots = []
seen_roots = set()

for candidate in roots:
    candidate = candidate.expanduser().resolve()

    if (
        candidate.is_dir()
        and str(candidate) not in seen_roots
    ):
        seen_roots.add(str(candidate))
        unique_roots.append(candidate)

candidate_dirs = set()
visited = 0
max_directories = 4000

for base in unique_roots:
    for current, directory_names, _ in os.walk(base):
        visited += 1

        if visited > max_directories:
            break

        current_path = Path(current)
        depth = len(current_path.relative_to(base).parts)

        if (
            current_path.name == "libero_spatial"
            and current_path.parent.name == "bddl_files"
        ):
            candidate_dirs.add(current_path.resolve())
            directory_names[:] = []
            continue

        if depth >= 8:
            directory_names[:] = []
            continue

        directory_names[:] = sorted(
            name
            for name in directory_names
            if name not in SKIP_DIRS
            and not name.startswith(".")
        )

    if visited > max_directories:
        break

search_truncated = visited > max_directories

print("LIBERO package source lookup:", package["status"])
print("Search roots inspected:", len(unique_roots))
print("Directory visits:", visited)
print("Search truncated:", search_truncated)
print("Candidate BDDL directories:", len(candidate_dirs))


section("3. EXAMINE EXACT RECORDED AND ALTERNATE REFERENCES")

reference_results = {}

for label, filename in REFERENCES.items():
    matches = []

    for directory in sorted(candidate_dirs):
        path = directory / filename

        if not path.is_file():
            continue

        raw = path.read_bytes()

        require(
            len(raw) < 1_000_000,
            "Unexpected oversized BDDL candidate",
        )

        decoded = raw.decode(
            "utf-8", errors="replace"
        )

        def extract(pattern):
            match = re.search(
                pattern,
                decoded,
                flags=re.IGNORECASE,
            )
            return match.group(1) if match else None

        matches.append({
            "path": str(path),
            "file_sha256": fingerprint(raw),
            "file_size": len(raw),
            "problem_identifier": extract(
                r"\(\s*define\s*\(\s*problem\s+([^\s)]+)"
            ),
            "domain_identifier": extract(
                r"\(\s*:domain\s+([^\s)]+)"
            ),
            "has_init_section": bool(
                re.search(
                    r"\(\s*:init\b",
                    decoded,
                    flags=re.IGNORECASE,
                )
            ),
            "has_goal_section": bool(
                re.search(
                    r"\(\s*:goal\b",
                    decoded,
                    flags=re.IGNORECASE,
                )
            ),
            "content_executed": False,
        })

    reference_results[label] = {
        "filename": filename,
        "matches": matches,
        "matches_found": len(matches),
    }

    print(label)
    print("  Filename:", filename)
    print("  Candidates found:", len(matches))

    for match in matches:
        print("  Path:", match["path"])
        print("  SHA256:", match["file_sha256"])
        print("  Problem:", match["problem_identifier"])
        print("  Domain:", match["domain_identifier"])

    if not matches:
        print("  Finding: NOT FOUND IN SEARCHED DIRECTORIES")


section("4. ASSESS TASK IDENTITY WITHOUT INFERENCE")

recorded = reference_results["recorded_name_candidate"]
alternate = reference_results["alternate_prior_reference"]

all_recorded_hashes = {
    item["file_sha256"] for item in recorded["matches"]
}

all_alternate_hashes = {
    item["file_sha256"] for item in alternate["matches"]
}

shared_hashes = sorted(
    all_recorded_hashes & all_alternate_hashes
)

distinct_filenames = RECORDED_BDDL != ALTERNATE_BDDL

require(
    distinct_filenames,
    "Expected two distinct historical references",
)

print("Recorded-reference filenames distinct: True")
print("Recorded-name candidate matches:", recorded["matches_found"])
print("Alternate-reference matches:", alternate["matches_found"])
print("Shared exact content fingerprints:", len(shared_hashes))

print("Recorded episode-to-BDDL identity: UNVERIFIED")
print("Historical task equivalence: UNVERIFIED")
print("BDDL-to-embedded-XML consistency: UNVERIFIED")
print("BDDL initialization runtime parity: UNVERIFIED")
print("Installed asset historical identity: UNVERIFIED")
print("No task equivalence inferred from filename similarity")


section("5. PRESERVE SCIENTIFIC RESTRICTIONS")

print("Original demonstration actions read: NO")
print("Original demonstration state values read: NO")
print("MuJoCo model loaded: NO")
print("LIBERO environment constructed: NO")
print("Robot actions executed: NO")
print("Pretrained policy inference: NO")
print("Runtime action adapter: NOT AUTHORIZED")
print("LIBERO rollout: NOT AUTHORIZED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("6. SAVE STRUCTURED BLOCK 4A EVIDENCE")

evidence = {
    "research_day": 39,
    "block": 4,
    "substep": "static_recorded_bddl_task_provenance",
    "baseline_commit": BASELINE,
    "recorded_at": datetime.now().astimezone().isoformat(),
    "status": "STATIC_BDDL_TASK_PROVENANCE_AUDIT_COMPLETED",
    "prior_block3_closure_verified": True,
    "original_dataset": dataset_metadata,
    "libero_source_discovery": package,
    "searched_directories": [
        str(item) for item in sorted(candidate_dirs)
    ],
    "directory_visit_count": visited,
    "search_truncated": search_truncated,
    "reference_candidates": reference_results,
    "historical_bddl_filenames_distinct": True,
    "shared_exact_content_hashes": shared_hashes,
    "dataset_bddl_identity_verified": False,
    "bddl_task_equivalence_verified": False,
    "bddl_embedded_xml_consistency_verified": False,
    "runtime_initialization_parity_verified": False,
    "historical_asset_identity_verified": False,
    "original_bddl_equivalence_verified": False,
    "global_policy_input_enforcement_verified": False,
    "global_adapter_enforcement_verified": False,
    "original_dataset_values_read_this_step": False,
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

expected = {
    "?? " + SCRIPT,
    "?? " + OUTPUT,
}

actual = set(
    git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    ).splitlines()
)

require(
    actual == expected,
    "Unexpected research artifact scope: "
    + repr(sorted(actual)),
)

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Git baseline changed",
)

print("PASS: Block 4A structured evidence saved")
print("PASS: exactly two new research artifacts")
print("PASS: prior committed research unchanged")
print("PASS: no dataset action or state values read")
print("PASS: no simulator construction or stepping")
print("PASS: no policy inference, optimizer or training")
print("PASS: original task equivalence remains UNVERIFIED")
print("PASS: G5/G6/G7 remain UNVERIFIED")
print("PASS: commit and push deferred for output review")

section("DAY 39 BLOCK 4A BDDL PROVENANCE AUDIT COMPLETE")
