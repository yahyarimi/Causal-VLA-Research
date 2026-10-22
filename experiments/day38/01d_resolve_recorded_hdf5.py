"""Day 38 Block 1D — recover the recorded LIBERO HDF5 path.

Preserve the unsuccessful 1C attempt, locate the exact original
demonstration filename, and inspect HDF5 metadata and schemas.

No expert action values, model inference, simulator execution,
optimizer activity, or training.
"""

from pathlib import Path
from datetime import datetime
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT.parent
HOME = Path.home()

SCRIPT = "experiments/day38/01d_resolve_recorded_hdf5.py"
OUTPUT = "outputs/day38/01d_recorded_hdf5_resolution.json"

EXPECTED_FILES = {
    "experiments/day38/01_audit_action_contract.py",
    "experiments/day38/01b_trace_action_execution.py",
    "experiments/day38/01c_verify_recorded_controller.py",
    "outputs/day38/01_action_contract_audit.json",
    "outputs/day38/01b_action_execution_trace.json",
    SCRIPT,
}

SKIP_DIRECTORIES = {
    ".git",
    ".cache",
    "__pycache__",
    "node_modules",
    "site-packages",
    "checkpoints",
    "models",
    "wandb",
    "build",
    "dist",
    "env",
    "venv",
    ".venv",
    "smolvla_local",
    "third_party",
}

MAX_DIRECTORIES = 60000
MAX_FILES = 2000000
MAX_MATCHES = 12


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def git_status():
    return set(
        subprocess.check_output(
            [
                "git", "status", "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def decode_metadata(value):
    """Decode small HDF5 attributes; never read dataset contents."""
    if hasattr(value, "size") and value.size > 10000:
        return {
            "type": type(value).__name__,
            "omitted_large_attribute": True,
        }

    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")

    if isinstance(value, str):
        if len(value) > 15000:
            return {
                "length": len(value),
                "preview": value[:600],
            }

        try:
            parsed = json.loads(value)
            return parsed
        except (ValueError, TypeError):
            return value

    if isinstance(value, (bool, int, float)) or value is None:
        return value

    if hasattr(value, "tolist"):
        return decode_metadata(value.tolist())

    if isinstance(value, (list, tuple)):
        if len(value) > 100:
            return {
                "length": len(value),
                "preview": [
                    decode_metadata(x) for x in value[:10]
                ],
            }

        return [decode_metadata(x) for x in value]

    return str(value)[:500]


section("DAY 38 BLOCK 1D — RECORDED HDF5 PATH RECOVERY")

require(
    git("rev-parse", "--short", "HEAD") == "f43f61c",
    "Unexpected Day 37 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "GitHub synchronization mismatch",
)

require(
    git_status() == {
        "?? " + item for item in EXPECTED_FILES
    },
    "Unexpected repository modifications: "
    + repr(sorted(git_status())),
)

require(
    not (ROOT / OUTPUT).exists(),
    "Refusing to overwrite resolution evidence",
)

prior = json.loads(
    (
        ROOT / "outputs/day38/01b_action_execution_trace.json"
    ).read_text(encoding="utf-8")
)

require(
    prior["status"] ==
    "ACTION_EXECUTION_SOURCE_TRACE_COMPLETED",
    "Previous source trace incomplete",
)

require(
    prior["optimizer_steps"] == 0,
    "Unexpected optimizer activity",
)

require(
    prior["adapter_conditioning_authorized"] is False,
    "Adapter conditioning unexpectedly authorized",
)

for gate in ("G5", "G6", "G7"):
    require(
        prior["gates"][gate] == "UNVERIFIED",
        "Scientific gate unexpectedly promoted",
    )

print("PASS: Git baseline and exact untracked scope")
print("PASS: previous Block 1B evidence verified")
print("PASS: unsuccessful Block 1C preserved unchanged")


section("1. RECOVER THE ORIGINAL DATASET REFERENCE")

source = json.loads(
    (
        ROOT / "outputs/day31/01_instruction_acquisition_audit.json"
    ).read_text(encoding="utf-8")
)

original_reference = str(source["source_task_file"])
basename = Path(original_reference).name
episode = str(source["source_episode"])
timestep = int(source["source_timestep"])

require(
    basename.endswith((".hdf5", ".h5")),
    "Unexpected demonstration file extension",
)

require(
    basename == Path(basename).name,
    "Invalid demonstration basename",
)

require(
    timestep >= 0,
    "Invalid timestep",
)

print("Day 31 recorded reference:", original_reference)
print("Exact target filename:", basename)
print("Episode:", episode)
print("Timestep:", timestep)

print(
    "Reference is an absolute path:",
    Path(original_reference).is_absolute()
)


section("2. SEARCH LOCAL RESEARCH DIRECTORIES")

roots = [
    THESIS,
    HOME / "datasets",
    HOME / "data",
    HOME / "Downloads",
]

# Direct references are checked first. The walk below searches
# filenames only, without opening other dataset contents.
direct_candidates = [
    Path(original_reference).expanduser(),
    THESIS / original_reference,
    ROOT / original_reference,
]

found = {}

for candidate in direct_candidates:
    if candidate.is_file() and candidate.name == basename:
        resolved = candidate.resolve()
        found[str(resolved)] = resolved

directories_checked = 0
files_checked = 0
search_truncated = False

for root in roots:
    if not root.is_dir():
        continue

    for current, directories, filenames in os.walk(
        root,
        followlinks=False,
    ):
        directories_checked += 1
        files_checked += len(filenames)

        if (
            directories_checked > MAX_DIRECTORIES
            or files_checked > MAX_FILES
            or len(found) >= MAX_MATCHES
        ):
            search_truncated = True
            break

        directories[:] = [
            directory
            for directory in directories
            if directory not in SKIP_DIRECTORIES
            and not directory.startswith(".")
            and not (Path(current) / directory).is_symlink()
        ]

        if basename in filenames:
            candidate = Path(current) / basename

            if candidate.is_file():
                resolved = candidate.resolve()
                found[str(resolved)] = resolved

    if search_truncated:
        break

matches = sorted(found.values(), key=str)

print("Directories visited:", directories_checked)
print("Directory entries examined:", files_checked)
print("Search truncated:", search_truncated)
print("Exact filename matches:", len(matches))

for index, candidate in enumerate(matches, start=1):
    print(f"  MATCH {index}: {candidate}")
    print("    Size bytes:", candidate.stat().st_size)

if not matches:
    print(
        "DIAGNOSTIC: Original HDF5 not found in searched roots."
    )
    print(
        "The missing file must be located before the "
        "recorded-controller metadata audit can continue."
    )


section("3. INSPECT MATCHED FILE METADATA — NO ACTION VALUES")

inspections = []

if matches:
    import h5py

    for candidate in matches:
        entry = {
            "path": str(candidate),
            "file_size_bytes": candidate.stat().st_size,
            "read_only": True,
            "expert_action_values_read": False,
            "attribute_groups": {},
            "action_dataset_schemas": {},
            "episode_group_found": False,
        }

        try:
            with h5py.File(candidate, "r") as handle:
                group_paths = [
                    ("root", "/"),
                    ("data", "/data"),
                    ("recorded_episode", f"/data/{episode}"),
                    ("alternate_episode", f"/{episode}"),
                ]

                for label, group_path in group_paths:
                    if group_path == "/":
                        group = handle
                    elif group_path.lstrip("/") in handle:
                        group = handle[group_path.lstrip("/")]
                    else:
                        continue

                    if not isinstance(group, h5py.Group):
                        continue

                    entry["attribute_groups"][label] = {
                        str(key): decode_metadata(value)
                        for key, value in group.attrs.items()
                    }

                    if label in (
                        "recorded_episode",
                        "alternate_episode",
                    ):
                        entry["episode_group_found"] = True
                        entry["episode_keys"] = sorted(
                            group.keys()
                        )[:80]

                for path in (
                    f"data/{episode}/actions",
                    f"{episode}/actions",
                    f"data/{episode}/action",
                    f"{episode}/action",
                ):
                    if path not in handle:
                        continue

                    dataset = handle[path]

                    if isinstance(dataset, h5py.Dataset):
                        entry["action_dataset_schemas"][path] = {
                            "shape": list(dataset.shape),
                            "dtype": str(dataset.dtype),
                            "values_read": False,
                        }

                entry["metadata_inspection_succeeded"] = True

        except Exception as exc:
            entry["metadata_inspection_succeeded"] = False
            entry["error_type"] = type(exc).__name__
            entry["error_message"] = str(exc)[:400]

        inspections.append(entry)

        print("\nFILE:", candidate)
        print(
            "Metadata inspection:",
            "PASSED" if entry[
                "metadata_inspection_succeeded"
            ] else "FAILED",
        )
        print(
            "Recorded episode group found:",
            entry["episode_group_found"],
        )

        for label, attrs in entry["attribute_groups"].items():
            print("ATTRIBUTES:", label)
            print(
                json.dumps(
                    attrs, indent=2, default=str
                )[:3500]
            )

        for name, schema in entry[
            "action_dataset_schemas"
        ].items():
            print("ACTION SCHEMA:", name, schema)


section("4. INTERPRET THE RESULTS")

if len(matches) == 1:
    resolution = "ONE_EXACT_FILENAME_MATCH_FOUND"
elif len(matches) > 1:
    resolution = "MULTIPLE_EXACT_FILENAME_MATCHES_FOUND"
else:
    resolution = "ORIGINAL_HDF5_NOT_LOCATED"

metadata_passed = any(
    item.get("metadata_inspection_succeeded") is True
    and item["episode_group_found"] is True
    for item in inspections
)

print("File resolution:", resolution)
print("Recorded episode metadata accessible:", metadata_passed)
print("Expert action values read: NO")
print("Exact controller identity: NOT YET VERIFIED")
print("Action units/calibration: UNVERIFIED")
print("Simulator actions executed: NO")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("5. SAVE PATH-RESOLUTION EVIDENCE")

evidence = {
    "research_day": 38,
    "block": 1,
    "substep": "recorded_hdf5_path_recovery",
    "baseline_commit": "f43f61c",
    "recorded_at":
        datetime.now().astimezone().isoformat(),
    "status": "RECORDED_HDF5_PATH_DIAGNOSTIC_COMPLETED",
    "original_day31_reference": original_reference,
    "demonstration_basename": basename,
    "episode": episode,
    "timestep": timestep,
    "search_roots": [
        str(path) for path in roots
    ],
    "directories_checked": directories_checked,
    "entries_checked": files_checked,
    "search_truncated": search_truncated,
    "resolution": resolution,
    "exact_matches": [
        str(path) for path in matches
    ],
    "metadata_inspections": inspections,
    "recorded_episode_metadata_accessible": metadata_passed,
    "original_block1c_failure_preserved": True,
    "expert_action_values_read": False,
    "model_weights_loaded": False,
    "policy_inference_executed": False,
    "simulator_actions_executed": False,
    "controller_configuration_verified": False,
    "action_units_verified": False,
    "libero_action_calibration_verified": False,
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
    git_status() == {
        "?? " + item
        for item in EXPECTED_FILES | {OUTPUT}
    },
    "Unexpected repository changes",
)

print("PASS: diagnostic evidence saved")
print("PASS: original Block 1C script preserved")
print("PASS: original demonstrations unchanged")
print("PASS: no expert action values read")
print("PASS: no model inference or simulator execution")
print("PASS: no optimizer or training")
print("PASS: research restrictions unchanged")

section("DAY 38 BLOCK 1D PATH DIAGNOSTIC COMPLETE")
