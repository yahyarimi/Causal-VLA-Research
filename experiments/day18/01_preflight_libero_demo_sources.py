"""
Day 18 Block 1 — Read-only LIBERO demonstration-source preflight.

Scheduled research date: 2026-10-03
Actual catch-up execution: 2026-10-06

Purpose:
- verify the exact research Git checkpoint;
- inspect the local LIBERO and LeRobot source trees;
- identify demonstration-download mechanisms;
- inspect current local dataset directories;
- record package availability;
- make no network requests, downloads, installs,
  simulation calls, model inference, or training.

This script writes only its JSON audit artifact inside
the MSc thesis repository.
"""

from pathlib import Path
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

OUTPUT = Path(
    "outputs/day18/01_libero_demo_source_preflight.json"
)

EXPECTED_START = "c4f546d"

LIBERO_ROOT = (
    Path.home()
    / "msc_thesis"
    / "third_party"
    / "LIBERO"
)

LEROBOT_ROOT = (
    Path.home()
    / "msc_thesis"
    / "third_party"
    / "lerobot"
)

LOCAL_DATASET_ROOT = (
    Path.home()
    / "msc_thesis"
    / "data"
    / "libero"
    / "datasets"
)

EXPECTED_WORKING_FILES = {
    "experiments/day18/01_preflight_libero_demo_sources.py",
    str(OUTPUT),
    "outputs/day18/01_libero_demo_source_preflight.txt",
}

SEARCH_PATTERNS = [
    re.compile(
        r"download_libero_datasets",
        re.IGNORECASE,
    ),
    re.compile(
        r"human teleoperation",
        re.IGNORECASE,
    ),
    re.compile(
        r"use[-_]huggingface",
        re.IGNORECASE,
    ),
    re.compile(
        r"libero_spatial",
        re.IGNORECASE,
    ),
    re.compile(
        r"libero_object",
        re.IGNORECASE,
    ),
    re.compile(
        r"libero_goal",
        re.IGNORECASE,
    ),
    re.compile(
        r"libero_100",
        re.IGNORECASE,
    ),
    re.compile(
        r"\.hdf5\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\.h5\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"get_libero_path",
        re.IGNORECASE,
    ),
    re.compile(
        r"dataset",
        re.IGNORECASE,
    ),
]

TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".json",
    ".sh",
    ".cfg",
    ".toml",
}

DATA_SUFFIXES = {
    ".hdf5",
    ".h5",
    ".npz",
    ".npy",
    ".zarr",
    ".parquet",
    ".arrow",
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def git_project(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    ).decode().strip()

def sha256_file(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)
    return h.hexdigest()

def repo_info(path):
    path = Path(path)

    info = {
        "path": str(path),
        "exists": path.exists(),
        "is_directory": path.is_dir(),
        "is_git_repository": False,
        "head_commit": None,
        "branch": None,
        "origin_url": None,
        "working_tree_clean": None,
    }

    if not path.is_dir():
        return info

    probe = subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "rev-parse",
            "--is-inside-work-tree",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )

    if (
        probe.returncode != 0
        or probe.stdout.strip() != "true"
    ):
        return info

    info["is_git_repository"] = True

    def run(*args):
        result = subprocess.run(
            ["git", "-C", str(path), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip()

    info["head_commit"] = run(
        "rev-parse", "HEAD"
    )

    info["branch"] = run(
        "branch", "--show-current"
    )

    info["origin_url"] = run(
        "remote", "get-url", "origin"
    )

    status = run(
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )

    if status is not None:
        info["working_tree_clean"] = (
            status == ""
        )

    return info

def package_status(name):
    try:
        spec = importlib.util.find_spec(name)
    except Exception as exc:
        return {
            "available": False,
            "origin": None,
            "error": repr(exc),
        }

    return {
        "available": spec is not None,
        "origin": (
            str(spec.origin)
            if spec is not None
            and spec.origin is not None
            else None
        ),
        "error": None,
    }

def file_inventory(root):
    root = Path(root)

    result = {
        "exists": root.exists(),
        "directories": 0,
        "files": 0,
        "total_bytes": 0,
        "data_files": [],
    }

    if not root.is_dir():
        return result

    for dirpath, dirnames, filenames in os.walk(
        root
    ):
        result["directories"] += len(dirnames)

        for filename in filenames:
            path = Path(dirpath) / filename

            try:
                size = path.stat().st_size
            except OSError:
                continue

            result["files"] += 1
            result["total_bytes"] += size

            suffix = path.suffix.lower()

            if suffix in DATA_SUFFIXES:
                result["data_files"].append({
                    "path": str(path),
                    "size_bytes": size,
                    "suffix": suffix,
                })

    result["data_files"].sort(
        key=lambda x: x["path"]
    )

    return result

def inspect_exact_file(path):
    path = Path(path)

    result = {
        "path": str(path),
        "exists": path.is_file(),
        "size_bytes": None,
        "sha256": None,
        "matching_lines": [],
    }

    if not path.is_file():
        return result

    result["size_bytes"] = path.stat().st_size
    result["sha256"] = sha256_file(path)

    # Avoid accidentally loading unexpectedly
    # large files during a source audit.
    if path.stat().st_size > 4 * 1024 * 1024:
        return result

    try:
        content = path.read_text(
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return result

    for line_number, line in enumerate(
        content.splitlines(),
        1,
    ):
        matched = [
            pattern.pattern
            for pattern in SEARCH_PATTERNS
            if pattern.search(line)
        ]

        if matched:
            result["matching_lines"].append({
                "line": line_number,
                "text": line.strip()[:500],
                "patterns": matched,
            })

    return result

def bounded_text_search(root, max_files=5000):
    root = Path(root)

    result = {
        "root": str(root),
        "exists": root.is_dir(),
        "files_examined": 0,
        "matches": [],
        "truncated": False,
    }

    if not root.is_dir():
        return result

    files_seen = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue

        files_seen += 1

        if files_seen > max_files:
            result["truncated"] = True
            break

        result["files_examined"] += 1

        try:
            if path.stat().st_size > 2 * 1024 * 1024:
                continue

            text = path.read_text(
                encoding="utf-8",
                errors="replace",
            )

        except OSError:
            continue

        for line_number, line in enumerate(
            text.splitlines(),
            1,
        ):
            matched = [
                pattern.pattern
                for pattern in SEARCH_PATTERNS
                if pattern.search(line)
            ]

            if not matched:
                continue

            result["matches"].append({
                "file": str(
                    path.relative_to(root)
                ),
                "line": line_number,
                "text": line.strip()[:500],
                "patterns": matched,
            })

            if len(result["matches"]) >= 250:
                result["truncated"] = True
                return result

    return result

print("=" * 76)
print("DAY 18 BLOCK 1 — LOCAL LIBERO DEMO-SOURCE PREFLIGHT")
print("=" * 76)

# --------------------------------------------------
# 1. Exact MSc-repository checkpoint.
# --------------------------------------------------

require(
    git_project("branch", "--show-current")
    == "main",
    "Unexpected thesis Git branch",
)

require(
    git_project(
        "rev-parse", "--short", "HEAD"
    ) == EXPECTED_START,
    "Unexpected local starting commit",
)

require(
    git_project(
        "rev-parse", "--short", "origin/main"
    ) == EXPECTED_START,
    "Remote-tracking checkpoint differs",
)

require(
    subprocess.run(
        ["git", "diff", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Tracked thesis files are modified",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected staged files",
)

untracked = set(filter(
    None,
    git_project(
        "ls-files",
        "--others",
        "--exclude-standard",
    ).splitlines(),
))

require(
    untracked <= EXPECTED_WORKING_FILES,
    "Unexpected untracked files: "
    + repr(
        sorted(
            untracked
            - EXPECTED_WORKING_FILES
        )
    ),
)

print("PASS: clean Day 17 closure checkpoint c4f546d")
print("PASS: Day 18 working files isolated")

# --------------------------------------------------
# 2. Environment inventory.
# --------------------------------------------------

packages = {
    name: package_status(name)
    for name in (
        "libero",
        "lerobot",
        "h5py",
        "datasets",
        "huggingface_hub",
        "zarr",
        "pyarrow",
    )
}

environment = {
    "conda_default_env": os.environ.get(
        "CONDA_DEFAULT_ENV"
    ),
    "python_executable": sys.executable,
    "python_version": platform.python_version(),
    "platform": platform.platform(),
    "packages": packages,
}

print(
    "Active conda environment:",
    environment["conda_default_env"],
)

for name, status in packages.items():
    print(
        f"Package {name}:",
        "AVAILABLE"
        if status["available"]
        else "NOT FOUND",
    )

# --------------------------------------------------
# 3. Local source-repository provenance.
# --------------------------------------------------

libero_repo = repo_info(LIBERO_ROOT)
lerobot_repo = repo_info(LEROBOT_ROOT)

print()
print("LIBERO source root:", LIBERO_ROOT)
print("LIBERO exists:", libero_repo["exists"])
print(
    "LIBERO Git repository:",
    libero_repo["is_git_repository"],
)
print(
    "LIBERO origin:",
    libero_repo["origin_url"],
)
print(
    "LIBERO HEAD:",
    libero_repo["head_commit"],
)

print()
print("LeRobot source root:", LEROBOT_ROOT)
print("LeRobot exists:", lerobot_repo["exists"])
print(
    "LeRobot origin:",
    lerobot_repo["origin_url"],
)
print(
    "LeRobot HEAD:",
    lerobot_repo["head_commit"],
)

# --------------------------------------------------
# 4. Inspect exact upstream-relevant local files.
# --------------------------------------------------

exact_candidates = [
    LIBERO_ROOT / "README.md",
    LIBERO_ROOT
    / "benchmark_scripts"
    / "download_libero_datasets.py",
    LIBERO_ROOT
    / "libero"
    / "libero"
    / "__init__.py",
    LIBERO_ROOT
    / "libero"
    / "libero"
    / "benchmark"
    / "__init__.py",
]

exact_files = [
    inspect_exact_file(path)
    for path in exact_candidates
]

print()
for item in exact_files:
    print(
        "Source file:",
        item["path"],
        "FOUND"
        if item["exists"]
        else "MISSING",
    )

# --------------------------------------------------
# 5. Bounded read-only source search.
# --------------------------------------------------

libero_search = bounded_text_search(
    LIBERO_ROOT,
    max_files=5000,
)

print()
print(
    "LIBERO text files examined:",
    libero_search["files_examined"],
)
print(
    "LIBERO relevant source matches:",
    len(libero_search["matches"]),
)
print(
    "LIBERO source search truncated:",
    libero_search["truncated"],
)

# --------------------------------------------------
# 6. Existing dataset inventory.
# --------------------------------------------------

local_dataset_inventory = file_inventory(
    LOCAL_DATASET_ROOT
)

# Also look for data files directly under the
# local LIBERO source tree, without opening them.
libero_data_inventory = {
    "root": str(LIBERO_ROOT),
    "data_files": [],
}

if LIBERO_ROOT.is_dir():
    for path in sorted(
        LIBERO_ROOT.rglob("*")
    ):
        if (
            path.is_file()
            and path.suffix.lower()
            in DATA_SUFFIXES
        ):
            try:
                size = path.stat().st_size
            except OSError:
                continue

            libero_data_inventory[
                "data_files"
            ].append({
                "path": str(path),
                "size_bytes": size,
                "suffix": path.suffix.lower(),
            })

print()
print(
    "Configured local dataset root:",
    LOCAL_DATASET_ROOT,
)
print(
    "Dataset-root file count:",
    local_dataset_inventory["files"],
)
print(
    "Dataset-root demonstration-like files:",
    len(
        local_dataset_inventory["data_files"]
    ),
)
print(
    "Demonstration-like files under LIBERO tree:",
    len(
        libero_data_inventory["data_files"]
    ),
)

# --------------------------------------------------
# 7. Persist audit evidence.
# --------------------------------------------------

audit = {
    "schema_version":
        "day18_block1_demo_source_preflight_v1",

    "scheduled_research_date": "2026-10-03",
    "actual_catchup_execution_date": "2026-10-06",
    "starting_commit": EXPECTED_START,

    "scope": {
        "network_requests_performed": 0,
        "downloads_performed": 0,
        "packages_installed": 0,
        "files_modified_outside_project": 0,
        "model_inference_executions": 0,
        "training_steps": 0,
        "simulator_actions": 0,
    },

    "environment": environment,

    "libero_repository": libero_repo,
    "lerobot_repository": lerobot_repo,

    "exact_source_files": exact_files,
    "libero_bounded_source_search": libero_search,

    "configured_local_dataset_root":
        str(LOCAL_DATASET_ROOT),

    "local_dataset_inventory":
        local_dataset_inventory,

    "libero_tree_data_inventory":
        libero_data_inventory,

    "official_upstream_facts_to_verify_independently": {
        "claimed_demo_origin":
            "human teleoperation demonstrations",
        "claimed_download_script":
            "benchmark_scripts/download_libero_datasets.py",
        "claimed_downloadable_suites": [
            "libero_spatial",
            "libero_object",
            "libero_100",
            "libero_goal",
        ],
        "claimed_huggingface_option": True,
        "claimed_dataset_license": "CC BY 4.0",
        "status":
            "web facts not treated as locally verified by this script",
    },

    "expert_demonstration_files_locally_verified": False,
    "real_reasoning_annotations_accepted": 0,
    "real_episode_safe_splits_verified": False,

    "training_readiness_gates": {
        "G1_field_semantics": "unverified",
        "G2_ground_truth_annotations": "unverified",
        "G3_leakage_safe_splits": "unverified",
        "G4_native_training_loss": "unverified",
        "G5_parameter_isolation": "unverified",
        "G6_controls_and_metrics": "unverified",
        "G7_compute_and_safety": "unverified",
    },
}

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT.write_text(
    json.dumps(
        audit,
        indent=2,
        sort_keys=True,
    ) + "\n",
    encoding="utf-8",
)

print()
print("Created:", OUTPUT)
print()
print("PASS: no network requests")
print("PASS: no downloads or installs")
print("PASS: no simulation or model execution")
print("PASS: no expert-demo verification claimed")
print("PASS: all seven readiness gates remain unverified")
print("DAY 18 BLOCK 1 LOCAL PREFLIGHT: PASS")
