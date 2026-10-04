"""
Day 17 Block 2 — LIBERO annotation feasibility audit.

Scheduled: 2026-10-02
Actual catch-up: 2026-10-05

Read-only inspection of archived observations and static
LIBERO task assets. Writes only new audit artifacts.

No inference, training, simulator initialization,
trajectory generation, or dataset downloads.
"""

from pathlib import Path
import hashlib
import json
import os
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = Path.home() / "msc_thesis"

DATASET_DIR = WORKSPACE / "data/libero/datasets"

LIBERO_ROOT = WORKSPACE / "third_party/LIBERO"
LIBERO_PACKAGE = LIBERO_ROOT / "libero/libero"

BDDL_DIR = LIBERO_PACKAGE / "bddl_files/libero_spatial"
INIT_DIR = LIBERO_PACKAGE / "init_files/libero_spatial"

REPORT = Path(
    "reports/datasets/day17_libero_annotation_feasibility.md"
)

MANIFEST = Path(
    "outputs/day17/04_libero_feasibility_audit.json"
)

SNAPSHOT_DIR = Path(
    "outputs/day10/multistate_observations"
)

SOURCE_FILES = [
    Path(
        "outputs/day10/multistate_observation_export.json"
    ),
    Path(
        "outputs/day07/smolvla_observation_contract.json"
    ),
    Path(
        "outputs/day17/01_annotation_contract_manifest.json"
    ),
    Path(
        "schemas/reasoning/day17_annotation_v1.schema.json"
    ),
]

SNAPSHOTS = [
    SNAPSHOT_DIR / f"task_00_state_{i:02d}.npz"
    for i in range(5)
]

EXPECTED_STATE_FIELDS = {
    "agentview_image": (256, 256, 3),
    "wrist_image": (256, 256, 3),
    "eef_position": (3,),
    "eef_quaternion": (4,),
    "gripper_qpos": (2,),
}


def check(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_once(path, content):
    full = ROOT / path
    full.parent.mkdir(parents=True, exist_ok=True)

    if full.exists():
        check(
            full.read_text(encoding="utf-8") == content,
            f"Existing audit differs: {path}",
        )
        print("Verified existing:", path)
    else:
        full.write_text(content, encoding="utf-8")
        print("Created:", path)


print("=" * 74)
print("DAY 17 BLOCK 2 — DATASET FEASIBILITY AUDIT GENERATION")
print("=" * 74)

# ------------------------------------------------
# 1. Starting checkpoint and protected files.
# ------------------------------------------------

check(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Unexpected Git branch",
)

check(
    git("rev-parse", "--short", "HEAD")
    .decode().strip() == "0526459",
    "Unexpected starting commit",
)

check(
    git("rev-parse", "--short", "origin/main")
    .decode().strip() == "0526459",
    "Remote-tracking checkpoint differs",
)

allowed_changes = {
    "?? experiments/day17/04_generate_libero_feasibility_audit.py",
    "?? outputs/day17/04_libero_feasibility_generation.txt",
    "?? outputs/day17/04_libero_feasibility_audit.json",
    "?? reports/datasets/day17_libero_annotation_feasibility.md",
}

changes = {
    x.decode()
    for x in git(
        "status", "--porcelain=v1",
        "--untracked-files=all", "-z"
    ).split(b"\0")
    if x
}

check(
    changes <= allowed_changes,
    "Unexpected working changes: "
    + repr(sorted(changes - allowed_changes)),
)

check(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected staged changes",
)

closure = read_json(
    ROOT / "outputs/day16/10_catchup_closure_manifest.json"
)

form = ROOT / closure["original_form_path"]

check(
    fingerprint(form) == closure["original_form_sha256"],
    "Original UESTC form fingerprint mismatch",
)

print("PASS: correct clean research baseline")
print("PASS: original university form protected")

# ------------------------------------------------
# 2. Preserve input provenance.
# ------------------------------------------------

source_hashes = {}

for relative in SOURCE_FILES + SNAPSHOTS:
    path = ROOT / relative

    check(
        path.is_file(),
        f"Missing source file: {relative}",
    )

    source_hashes[str(relative)] = fingerprint(path)

print(
    "PASS:",
    f"{len(source_hashes)}/{len(source_hashes)}",
    "research-source fingerprints collected",
)

# ------------------------------------------------
# 3. Bounded scan for demonstration containers.
# ------------------------------------------------

CONTAINER_EXTENSIONS = {
    ".hdf5", ".h5", ".zarr",
    ".parquet", ".arrow", ".tfrecord",
}

POSSIBLE_ARCHIVE_EXTENSIONS = {
    ".zip", ".tar", ".npz",
    ".pkl", ".jsonl",
}

def scan_dataset_directory(root):
    result = {
        "path": str(root),
        "exists": root.is_dir(),
        "directories_scanned": 0,
        "files_scanned": 0,
        "truncated": False,
        "scan_errors": [],
        "demonstration_container_candidates": [],
        "possible_data_archives": [],
    }

    if not root.is_dir():
        return result

    for current, directories, files in os.walk(
        root,
        followlinks=False,
        onerror=lambda error: result[
            "scan_errors"
        ].append(str(error)),
    ):
        result["directories_scanned"] += 1

        current_path = Path(current)
        depth = len(
            current_path.relative_to(root).parts
        )

        directories.sort()
        files.sort()

        if depth >= 8:
            if directories:
                result["truncated"] = True
            directories[:] = []

        for name in list(directories):
            if name.lower().endswith(".zarr"):
                result[
                    "demonstration_container_candidates"
                ].append(str(current_path / name))
                directories.remove(name)

        for name in files:
            result["files_scanned"] += 1

            path = current_path / name
            suffix = path.suffix.lower()

            if suffix in CONTAINER_EXTENSIONS:
                result[
                    "demonstration_container_candidates"
                ].append(str(path))

            elif suffix in POSSIBLE_ARCHIVE_EXTENSIONS:
                result[
                    "possible_data_archives"
                ].append(str(path))

            if result["files_scanned"] >= 15000:
                result["truncated"] = True
                break

        if (
            result["files_scanned"] >= 15000
            or result["directories_scanned"] >= 400
        ):
            result["truncated"] = True
            break

    return result


dataset_scan = scan_dataset_directory(DATASET_DIR)

# Limit examples stored in the report; preserve counts.
container_count = len(
    dataset_scan["demonstration_container_candidates"]
)
archive_count = len(
    dataset_scan["possible_data_archives"]
)

print("Dataset directory exists:", dataset_scan["exists"])
print("Dataset directories inspected:",
      dataset_scan["directories_scanned"])
print("Dataset files inspected:",
      dataset_scan["files_scanned"])
print("Dataset scan truncated:", dataset_scan["truncated"])
print("Potential containers:", container_count)
print("Other candidate archives:", archive_count)

# ------------------------------------------------
# 4. Inspect static task and initialization assets.
# ------------------------------------------------

def bounded_files(directory, suffix=None, maximum=500):
    if not directory.is_dir():
        return [], False

    selected = []
    truncated = False

    for current, dirs, files in os.walk(
        directory, followlinks=False
    ):
        dirs.sort()

        for filename in sorted(files):
            if suffix and not filename.lower().endswith(suffix):
                continue

            if len(selected) >= maximum:
                truncated = True
                break

            selected.append(Path(current) / filename)

        if truncated:
            break

    return selected, truncated


bddl_files, bddl_truncated = bounded_files(
    BDDL_DIR, suffix=".bddl"
)

init_files, init_truncated = bounded_files(
    INIT_DIR
)

bddl_examples = []

for path in bddl_files[:3]:
    # Static task files are inspected as text, never executed.
    with path.open("rb") as stream:
        excerpt = stream.read(65536).decode(
            "utf-8", errors="replace"
        )

    bddl_examples.append({
        "path": str(path),
        "sha256": fingerprint(path),
        "goal_keyword_visible": ":goal" in excerpt.lower(),
        "objects_keyword_visible": (
            ":objects" in excerpt.lower()
        ),
    })

static_assets = {
    "libero_repository_exists": LIBERO_ROOT.is_dir(),
    "libero_python_package_exists": LIBERO_PACKAGE.is_dir(),
    "bddl_directory_exists": BDDL_DIR.is_dir(),
    "bddl_file_count_inspected": len(bddl_files),
    "bddl_count_truncated": bddl_truncated,
    "bddl_examples": bddl_examples,
    "initialization_directory_exists": INIT_DIR.is_dir(),
    "initialization_file_count_inspected": len(init_files),
    "initialization_count_truncated": init_truncated,
}

print("LIBERO source tree exists:",
      static_assets["libero_repository_exists"])
print("LIBERO-Spatial BDDL files:", len(bddl_files))
print("Initialization files:", len(init_files))

# ------------------------------------------------
# 5. Inspect archived genuine observations.
# ------------------------------------------------

snapshot_summaries = []

for index, relative in enumerate(SNAPSHOTS):
    path = ROOT / relative

    check(
        path.stat().st_size <= 20_000_000,
        "Snapshot unexpectedly large",
    )

    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)

        for name, expected_shape in EXPECTED_STATE_FIELDS.items():
            check(
                name in keys,
                f"Missing observation field {name}: {relative}",
            )

            check(
                tuple(archive[name].shape) == expected_shape,
                f"Unexpected shape for {name}: {relative}",
            )

        check(
            "task_instruction" in keys,
            f"No task instruction in {relative}",
        )

        instruction = str(
            archive["task_instruction"].item()
        )

        fields = {
            key: {
                "shape": list(archive[key].shape),
                "dtype": str(archive[key].dtype),
            }
            for key in sorted(archive.files)
        }

        check(
            all(
                key in keys
                for key in (
                    "task_id",
                    "state_id",
                    "seed",
                    "warmup_steps",
                )
            ),
            "Expected state metadata missing",
        )

        snapshot_summaries.append({
            "file": str(relative),
            "sha256": source_hashes[str(relative)],
            "field_metadata": fields,
            "task_instruction_sha256": hashlib.sha256(
                instruction.encode("utf-8")
            ).hexdigest(),
            "task_id": int(archive["task_id"]),
            "state_id": int(archive["state_id"]),
            "seed": int(archive["seed"]),
            "has_recorded_expert_actions": (
                "actions" in keys
                or "expert_actions" in keys
            ),
            "has_episode_trajectory": False,
            "has_reviewed_reasoning_labels": False,
        })

    check(
        snapshot_summaries[-1]["state_id"] == index,
        "Archived state ordering differs from expected index",
    )

check(
    len(snapshot_summaries) == 5,
    "Incorrect number of archived states",
)

check(
    len({
        s["state_id"] for s in snapshot_summaries
    }) == 5,
    "Duplicate archived state identifiers",
)

print("PASS: five archived states inspected")
print("PASS: dual-camera images and robot state available")
print("PASS: recorded instructions and state metadata available")

# ------------------------------------------------
# 6. Assess reasoning-field feasibility conservatively.
# ------------------------------------------------

field_assessment = {
    "q": {
        "meaning": "current_subtask",
        "available_evidence": [
            "task_instruction",
            "current_rgb_observations",
        ],
        "status": "requires_manual_semantic_review",
        "limitation": (
            "No verified timestep-level subtask labels "
            "or expert trajectory stage boundaries."
        ),
    },
    "e": {
        "meaning": "target_entity",
        "available_evidence": [
            "task_instruction",
            "rgb_observations",
            "static_bddl_task_metadata",
        ],
        "status": "requires_object_grounding",
        "limitation": (
            "No validated alignment between entity "
            "identifiers and visible object instances."
        ),
    },
    "rho": {
        "meaning": "spatial_relation",
        "available_evidence": [
            "rgb_observations",
            "static_bddl_task_metadata",
        ],
        "status": "requires_coordinate_frame_validation",
        "limitation": (
            "No approved coordinate-frame semantics "
            "or independently verified object poses."
        ),
    },
    "u": {
        "meaning": "intended_motion_and_gripper",
        "available_evidence": [
            "task_instruction",
            "robot_state",
        ],
        "status": "expert_action_ground_truth_unverified",
        "limitation": (
            "Observed gripper position is not expert "
            "gripper intention; expert action pairs "
            "have not been identified."
        ),
    },
    "g": {
        "meaning": "expected_resulting_state",
        "available_evidence": [
            "task_instruction",
            "static_bddl_goal_metadata",
        ],
        "status": "requires_temporal_semantic_review",
        "limitation": (
            "Intended results must be distinguished "
            "from future observed outcomes."
        ),
    },
}

check(
    list(field_assessment) == [
        "q", "e", "rho", "u", "g"
    ],
    "Incorrect reasoning-field representation",
)

# ------------------------------------------------
# 7. Generate a supervisor-readable report.
# ------------------------------------------------

table_rows = []

for field, item in field_assessment.items():
    table_rows.append(
        "| `{}` | {} | {} |".format(
            field,
            item["status"].replace("_", " "),
            item["limitation"],
        )
    )

report_text = f"""# Day 17 Block 2 — LIBERO Annotation Feasibility

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

**Scheduled research date:** October 2, 2026.

**Actual catch-up preparation:** October 5, 2026.

**Starting Git checkpoint:** `0526459`.

**Status:** Data-interface feasibility audit;
independent verification and Git checkpoint pending.

## 1. Objective

Assess whether currently accessible LIBERO sources support
the five-field reasoning annotation contract.

This is a source-availability and observation-interface
investigation, not a completed expert-demonstration
annotation study.

## 2. Available experimental resources

- LIBERO source installation located: {static_assets["libero_repository_exists"]}.
- LIBERO-Spatial BDDL files inspected: {len(bddl_files)}.
- LIBERO-Spatial initialization files inspected: {len(init_files)}.
- Existing LIBERO dataset directory: {dataset_scan["exists"]}.
- Dataset-root files inspected: {dataset_scan["files_scanned"]}.
- Candidate demonstration containers in that root: {container_count}.
- Other candidate data archives in that root: {archive_count}.
- Dataset scan incomplete: {dataset_scan["truncated"] or bool(dataset_scan["scan_errors"])}.

File presence or an extension alone is not proof that
a file contains suitable expert demonstrations.

No demonstration has been opened or validated here.

The source-tree scan is bounded and does not prove
that suitable demonstrations are absent elsewhere.

## 3. Archived observations

Five existing LIBERO-Spatial initial-state archives
were inspected with NumPy and `allow_pickle=False`.

Each contains:

- Agent-view RGB image: 256 x 256 x 3.
- Wrist RGB image: 256 x 256 x 3.
- End-effector position: 3 values.
- End-effector orientation quaternion: 4 values.
- Gripper joint positions: 2 values.
- A task instruction.
- Task ID, state ID, seed and warm-up metadata.

These are five archived initial observations from
one task, not five independently labeled expert
manipulation trajectories.

The inspected archives do not contain verified
expert-action trajectories or reviewed reasoning labels.

## 4. Reasoning-field feasibility

| Field | Assessment | Principal limitation |
|---|---|---|
{chr(10).join(table_rows)}

Gripper intention remains a component of the
existing `u` field; it is not a sixth field.

## 5. Temporal leakage and data provenance

The archived observations provide task and state
identifiers but do not establish demonstration
episode identifiers or expert action histories.

A future training dataset must explicitly preserve
episode membership and time ordering. Repeated
frames or transitions from one episode must not
cross training, validation and test partitions.

Expected outcomes cannot be treated as
already-observed future states when assessing
decision-time reasoning.

Static BDDL goal definitions do not automatically
provide reviewed timestep-level reasoning labels.

## 6. Scientific interpretation

The existing observation interface provides a
useful basis for studying candidate annotation
sources, but it does not establish a validated
five-field reasoning dataset.

A separate expert-demonstration source and
independent semantic annotation review are required
before making claims about ground-truth reasoning.

## 7. Next actions

1. Verify the actual expert-demonstration source,
   format, license and provenance.
2. Inspect demonstration episode/action/observation
   structure without modifying it.
3. Establish task-specific object grounding and
   spatial coordinate conventions.
4. Define human annotation and adjudication rules.
5. Design trajectory-grouped data partitions.
6. Verify the native policy training pathway before
   real adapter training.

## 8. Research integrity

All seven training-readiness gates remain unverified.

Additional pretrained-model inferences: 0.

Additional adapter-training steps: 0.

Additional simulator actions: 0.

The original UESTC midterm Word form was not modified.

**Conclusion:** Observation-level annotation feasibility
is partially established; validated reasoning labels
and expert demonstration trajectories remain unverified.
"""

write_once(REPORT, report_text)

# ------------------------------------------------
# 8. Machine-readable audit and provenance.
# ------------------------------------------------

audit = {
    "schema_version": "day17_block2_libero_feasibility_v1",
    "scheduled_research_date": "2026-10-02",
    "actual_preparation_date": "2026-10-05",
    "starting_commit": "0526459",
    "activity_type": "static_read_only_inspection",
    "research_source_sha256": source_hashes,
    "dataset_scan": dataset_scan,
    "static_task_assets": static_assets,
    "archived_observation_count": 5,
    "archived_observation_records": snapshot_summaries,
    "field_assessment": field_assessment,
    "reasoning_fields": ["q", "e", "rho", "u", "g"],
    "gripper_intention_in_u": True,
    "expert_demonstrations_verified": False,
    "real_semantic_annotations_verified": False,
    "real_annotations_accepted": 0,
    "episode_safe_splits_verified": False,
    "training_readiness_gates": (
        closure["training_readiness_gates"]
    ),
    "report_path": str(REPORT),
    "report_sha256": fingerprint(ROOT / REPORT),
    "additional_model_inferences": 0,
    "additional_adapter_training_steps": 0,
    "additional_simulator_actions": 0,
    "independent_verification_completed": False,
}

write_once(
    MANIFEST,
    json.dumps(audit, indent=2, sort_keys=True) + "\n",
)

# ------------------------------------------------
# 9. Final source protection.
# ------------------------------------------------

for relative, expected in source_hashes.items():
    check(
        fingerprint(ROOT / relative) == expected,
        f"Research source changed: {relative}",
    )

check(
    fingerprint(form) == closure["original_form_sha256"],
    "University form changed",
)

check(
    all(v == "unverified" for v in
        audit["training_readiness_gates"].values()),
    "Training-readiness status changed",
)

check(
    not audit["expert_demonstrations_verified"]
    and not audit["real_semantic_annotations_verified"],
    "Unsupported data validation claim",
)

print()
print("PASS: five archived observation sources examined")
print("PASS: five reasoning fields assessed conservatively")
print("PASS: dataset and static-task discovery recorded")
print("PASS: original research sources unchanged")
print("PASS: all seven training gates remain unverified")
print("PASS: no inference, training, or simulator execution")
print("DAY 17 BLOCK 2 FEASIBILITY GENERATION: PASS")
