"""
Day 17 Block 2: independent feasibility verification.

Scheduled research: 2026-10-02
Actual catch-up: 2026-10-05

Only existing files are read. Corrupted evidence is
tested in memory. No policy/simulator is imported.
"""

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np


ROOT = Path.cwd()
HOME = Path.home()
WORKSPACE = HOME / "msc_thesis"

DATA = WORKSPACE / "data/libero/datasets"
LIBERO = WORKSPACE / "third_party/LIBERO"
PACKAGE = LIBERO / "libero/libero"
BDDL = PACKAGE / "bddl_files/libero_spatial"
INIT = PACKAGE / "init_files/libero_spatial"

REPORT = (
    "reports/datasets/"
    "day17_libero_annotation_feasibility.md"
)

AUDIT = "outputs/day17/04_libero_feasibility_audit.json"

SOURCES = [
    "outputs/day10/multistate_observation_export.json",
    "outputs/day07/smolvla_observation_contract.json",
    "outputs/day17/01_annotation_contract_manifest.json",
    "schemas/reasoning/day17_annotation_v1.schema.json",
]

SNAPSHOTS = [
    "outputs/day10/multistate_observations/"
    f"task_00_state_{i:02d}.npz"
    for i in range(5)
]

EXPECTED_STATES = {
    "q": "requires_manual_semantic_review",
    "e": "requires_object_grounding",
    "rho": "requires_coordinate_frame_validation",
    "u": "expert_action_ground_truth_unverified",
    "g": "requires_temporal_semantic_review",
}

EXPECTED_SHAPES = {
    "agentview_image": [256, 256, 3],
    "wrist_image": [256, 256, 3],
    "eef_position": [3],
    "eef_quaternion": [4],
    "gripper_qpos": [2],
}

def require(condition, message):
    if not condition:
        raise AssertionError(message)

def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT
    )

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def load(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )

def read(path):
    return Path(path).read_text(encoding="utf-8")

print("=" * 72)
print("DAY 17 BLOCK 2 — INDEPENDENT FEASIBILITY VERIFICATION")
print("=" * 72)

# ---------------------------------------------------
# 1. Confirm the correct repository checkpoint.
# ---------------------------------------------------

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Incorrect branch",
)

require(
    git("rev-parse", "--short", "HEAD")
    .decode().strip() == "0526459",
    "Incorrect starting commit",
)

require(
    git("rev-parse", "--short", "origin/main")
    .decode().strip() == "0526459",
    "Remote-tracking mismatch",
)

require(
    subprocess.run(
        ["git", "diff", "--quiet"]
    ).returncode == 0,
    "Unexpected tracked modifications",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"]
    ).returncode == 0,
    "Already-staged changes",
)

allowed_untracked = {
    "experiments/day17/04_generate_libero_feasibility_audit.py",
    "experiments/day17/05_verify_libero_feasibility_audit.py",
    "outputs/day17/04_libero_feasibility_audit.json",
    "outputs/day17/04_libero_feasibility_generation.txt",
    "outputs/day17/05_libero_feasibility_verification.txt",
}

untracked = {
    name.decode()
    for name in git(
        "ls-files", "--others",
        "--exclude-standard", "-z"
    ).split(b"\0")
    if name
}

require(
    untracked <= allowed_untracked,
    "Unexpected untracked files: "
    + repr(sorted(untracked - allowed_untracked)),
)

# The report is intentionally ignored by a broad
# datasets/ rule. Do not change that rule.
require(
    Path(REPORT).is_file(),
    "Research report missing",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", REPORT]
    ).returncode == 0,
    "Expected report ignore rule not found",
)

print("PASS: clean, synchronized starting checkpoint")
print("PASS: research report located and ignore rule identified")

# ---------------------------------------------------
# 2. Reconstruct source and observation evidence.
# ---------------------------------------------------

expected_sources = set(SOURCES + SNAPSHOTS)
original_hashes = {
    path: sha(path)
    for path in expected_sources
}

expected_snapshots = []

for i, relative in enumerate(SNAPSHOTS):
    with np.load(relative, allow_pickle=False) as data:

        meta = {
            key: {
                "shape": list(data[key].shape),
                "dtype": str(data[key].dtype)
            }
            for key in sorted(data.files)
        }

        for field, shape in EXPECTED_SHAPES.items():
            require(
                field in meta
                and meta[field]["shape"] == shape,
                f"Unexpected original observation: {field}",
            )

        instruction = str(
            data["task_instruction"].item()
        )

        expected_snapshots.append({
            "file": relative,
            "sha256": sha(relative),
            "field_metadata": meta,
            "task_instruction_sha256":
                hashlib.sha256(
                    instruction.encode("utf-8")
                ).hexdigest(),
            "task_id": int(data["task_id"].item()),
            "state_id": int(data["state_id"].item()),
            "seed": int(data["seed"].item()),
            "has_recorded_expert_actions":
                ("actions" in data.files
                 or "expert_actions" in data.files),
            "has_episode_trajectory": False,
            "has_reviewed_reasoning_labels": False,
        })

        require(
            expected_snapshots[-1]["state_id"] == i,
            "Unexpected historical state index",
        )

require(DATA.is_dir(), "Dataset root unavailable")

# The original audit observed an empty dataset root.
# Recheck it instead of treating absence as a general
# statement about all possible LIBERO installations.
require(
    not any(DATA.iterdir()),
    "Dataset directory has changed since audit",
)

require(
    LIBERO.is_dir()
    and PACKAGE.is_dir()
    and BDDL.is_dir()
    and INIT.is_dir(),
    "Static LIBERO source assets unavailable",
)

bddl_files = sorted(
    p for p in BDDL.rglob("*.bddl") if p.is_file()
)

init_files = sorted(
    p for p in INIT.rglob("*") if p.is_file()
)

require(
    len(bddl_files) == 10 and len(init_files) == 20,
    "Static task inventory differs from generation",
)

print("PASS: five archived observations reconstructed")
print("PASS: empty inspected demonstration directory")
print("PASS: 10 BDDL and 20 initialization files located")

closure = load(
    "outputs/day16/10_catchup_closure_manifest.json"
)

form = closure["original_form_path"]

require(
    sha(form) == closure["original_form_sha256"],
    "Original UESTC Word form changed",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", form]
    ).returncode == 0,
    "Original university form is not ignored",
)

# ---------------------------------------------------
# 3. Independent audit acceptance function.
# ---------------------------------------------------

def verify(candidate):

    require(
        candidate["schema_version"]
        == "day17_block2_libero_feasibility_v1",
        "Incorrect audit schema",
    )

    require(
        candidate["scheduled_research_date"] == "2026-10-02"
        and candidate["actual_preparation_date"] == "2026-10-05",
        "Incorrect research chronology",
    )

    require(
        candidate["starting_commit"] == "0526459",
        "Incorrect checkpoint",
    )

    require(
        candidate["activity_type"]
        == "static_read_only_inspection",
        "Unsupported research activity",
    )

    require(
        candidate["report_path"] == REPORT
        and candidate["report_sha256"] == sha(REPORT),
        "Report fingerprint or path mismatch",
    )

    sources = candidate["research_source_sha256"]

    require(
        set(sources) == expected_sources,
        "Unexpected research-source inventory",
    )

    for path, expected in original_hashes.items():
        require(
            sources[path] == expected
            and sha(path) == expected,
            "Research-source fingerprint mismatch",
        )

    scan = candidate["dataset_scan"]

    require(
        scan["path"] == str(DATA),
        "Dataset path mismatch",
    )

    require(
        scan["exists"] is True
        and scan["directories_scanned"] == 1
        and scan["files_scanned"] == 0,
        "Dataset inventory inconsistent",
    )

    require(
        scan["truncated"] is False
        and scan["scan_errors"] == [],
        "Dataset scan incomplete",
    )

    require(
        scan["demonstration_container_candidates"] == []
        and scan["possible_data_archives"] == [],
        "Unsupported dataset availability claim",
    )

    static = candidate["static_task_assets"]

    for key in (
        "libero_repository_exists",
        "libero_python_package_exists",
        "bddl_directory_exists",
        "initialization_directory_exists",
    ):
        require(
            static[key] is True,
            "Incorrect static-asset existence",
        )

    require(
        static["bddl_file_count_inspected"] == 10
        and static["initialization_file_count_inspected"] == 20,
        "Static file counts differ",
    )

    require(
        static["bddl_count_truncated"] is False
        and static["initialization_count_truncated"] is False,
        "Static source inventory truncated",
    )

    examples = static["bddl_examples"]

    require(
        len(examples) == 3,
        "Unexpected BDDL example count",
    )

    for i, entry in enumerate(examples):
        path = bddl_files[i]

        require(
            entry["path"] == str(path)
            and entry["sha256"] == sha(path),
            "BDDL file provenance mismatch",
        )

        snippet = path.open("rb").read(65536).decode(
            "utf-8", errors="replace"
        ).lower()

        require(
            entry["goal_keyword_visible"]
            == (":goal" in snippet)
            and entry["objects_keyword_visible"]
            == (":objects" in snippet),
            "BDDL metadata inspection mismatch",
        )

    require(
        type(candidate["archived_observation_count"]) is int
        and candidate["archived_observation_count"] == 5,
        "Incorrect observation count",
    )

    records = candidate["archived_observation_records"]

    require(
        len(records) == 5,
        "Missing archived observation records",
    )

    for recorded, expected in zip(records, expected_snapshots):
        require(
            recorded == expected,
            "Archived observation metadata mismatch",
        )

        require(
            recorded["has_recorded_expert_actions"] is False
            and recorded["has_episode_trajectory"] is False
            and recorded["has_reviewed_reasoning_labels"] is False,
            "Unsupported expert-data claim",
        )

    require(
        candidate["reasoning_fields"]
        == ["q", "e", "rho", "u", "g"],
        "Incorrect reasoning fields",
    )

    require(
        candidate["gripper_intention_in_u"] is True,
        "Gripper intention incorrectly separated",
    )

    assessments = candidate["field_assessment"]

    require(
        set(assessments) == set(EXPECTED_STATES),
        "Missing or invented reasoning field",
    )

    for field, status in EXPECTED_STATES.items():
        entry = assessments[field]

        require(
            entry["status"] == status,
            "Premature field-grounding claim",
        )

        require(
            isinstance(entry["limitation"], str)
            and len(entry["limitation"]) >= 20,
            "Research limitation missing",
        )

        require(
            isinstance(entry["available_evidence"], list)
            and bool(entry["available_evidence"]),
            "Field evidence description missing",
        )

    for key in (
        "expert_demonstrations_verified",
        "real_semantic_annotations_verified",
        "episode_safe_splits_verified",
        "independent_verification_completed",
    ):
        require(
            candidate[key] is False,
            "Unverified research outcome claimed: " + key,
        )

    require(
        type(candidate["real_annotations_accepted"]) is int
        and candidate["real_annotations_accepted"] == 0,
        "Real annotation count unsupported",
    )

    require(
        candidate["training_readiness_gates"]
        == closure["training_readiness_gates"]
        and len(candidate["training_readiness_gates"]) == 7
        and all(
            value == "unverified"
            for value in candidate[
                "training_readiness_gates"
            ].values()
        ),
        "Readiness gates improperly promoted",
    )

    for key in (
        "additional_model_inferences",
        "additional_adapter_training_steps",
        "additional_simulator_actions",
    ):
        require(
            type(candidate[key]) is int
            and candidate[key] == 0,
            "Unsupported additional research activity",
        )

    return True


audit = load(AUDIT)
verify(audit)

report = read(REPORT)

for phrase in (
    "# Day 17 Block 2 — LIBERO Annotation Feasibility",
    "five archived initial observations",
    "not five independently labeled expert",
    "All seven training-readiness gates remain unverified",
):
    require(
        phrase in report,
        "Required report qualification missing: " + phrase,
    )

generation_log = read(
    "outputs/day17/04_libero_feasibility_generation.txt"
)

require(
    "DAY 17 BLOCK 2 FEASIBILITY GENERATION: PASS"
    in generation_log,
    "Original audit generation did not pass",
)

print("PASS: 9/9 original research-source fingerprints")
print("PASS: archived field shapes, types and identifiers")
print("PASS: report fingerprint and scientific qualifications")
print("PASS: five-field feasibility classifications")
print("PASS: no expert demonstration or label claims")

# ---------------------------------------------------
# 4. Deliberate in-memory negative testing.
# ---------------------------------------------------

negative_tests = []

def reject(label, change):
    corrupted = copy.deepcopy(audit)
    change(corrupted)
    negative_tests.append((label, corrupted))

reject("wrong schema", lambda x: x.update(schema_version="wrong"))
reject("wrong schedule", lambda x: x.update(scheduled_research_date="2026-10-01"))
reject("backdated execution", lambda x: x.update(actual_preparation_date="2026-10-02"))
reject("wrong commit", lambda x: x.update(starting_commit="0000000"))
reject("simulator work claimed", lambda x: x.update(activity_type="simulator_execution"))
reject("wrong report path", lambda x: x.update(report_path="other.md"))
reject("corrupted report hash", lambda x: x.update(report_sha256="0"*64))

reject("missing source", lambda x: x["research_source_sha256"].pop(SOURCES[0]))
reject("changed source hash", lambda x: x["research_source_sha256"].update({SOURCES[0]:"0"*64}))

reject("wrong dataset root", lambda x: x["dataset_scan"].update(path="/tmp/dataset"))
reject("dataset nonexistent", lambda x: x["dataset_scan"].update(exists=False))
reject("fake scanned files", lambda x: x["dataset_scan"].update(files_scanned=100))
reject("fake scan completion", lambda x: x["dataset_scan"].update(truncated=True))
reject("hidden scan errors", lambda x: x["dataset_scan"].update(scan_errors=["permission denied"]))
reject("invented HDF5 file", lambda x: x["dataset_scan"]["demonstration_container_candidates"].append("/tmp/fake.hdf5"))
reject("invented archive", lambda x: x["dataset_scan"]["possible_data_archives"].append("/tmp/fake.zip"))

reject("source tree absent", lambda x: x["static_task_assets"].update(libero_repository_exists=False))
reject("incorrect BDDL count", lambda x: x["static_task_assets"].update(bddl_file_count_inspected=11))
reject("incorrect initialization count", lambda x: x["static_task_assets"].update(initialization_file_count_inspected=19))
reject("truncated BDDL search", lambda x: x["static_task_assets"].update(bddl_count_truncated=True))
reject("corrupted BDDL hash", lambda x: x["static_task_assets"]["bddl_examples"][0].update(sha256="0"*64))
reject("wrong BDDL text metadata", lambda x: x["static_task_assets"]["bddl_examples"][0].update(goal_keyword_visible=not x["static_task_assets"]["bddl_examples"][0]["goal_keyword_visible"]))

reject("fake sixth archive", lambda x: x.update(archived_observation_count=6))
reject("removed archive", lambda x: x["archived_observation_records"].pop())
reject("duplicate state identity", lambda x: x["archived_observation_records"][1].update(state_id=0))
reject("incorrect array shape", lambda x: x["archived_observation_records"][0]["field_metadata"]["agentview_image"].update(shape=[128,128,3]))
reject("changed instruction identity", lambda x: x["archived_observation_records"][0].update(task_instruction_sha256="0"*64))
reject("fabricated expert actions", lambda x: x["archived_observation_records"][0].update(has_recorded_expert_actions=True))
reject("fabricated trajectory", lambda x: x["archived_observation_records"][0].update(has_episode_trajectory=True))
reject("fabricated reviewed labels", lambda x: x["archived_observation_records"][0].update(has_reviewed_reasoning_labels=True))

reject("sixth reasoning field", lambda x: x["reasoning_fields"].append("gripper"))
reject("gripper field separation", lambda x: x.update(gripper_intention_in_u=False))
reject("promoted target grounding", lambda x: x["field_assessment"]["e"].update(status="verified"))
reject("removed task-stage limitation", lambda x: x["field_assessment"]["q"].update(limitation=""))
reject("missing spatial evidence", lambda x: x["field_assessment"]["rho"].update(available_evidence=[]))
reject("missing field assessment", lambda x: x["field_assessment"].pop("g"))

reject("expert data verified", lambda x: x.update(expert_demonstrations_verified=True))
reject("semantic labels verified", lambda x: x.update(real_semantic_annotations_verified=True))
reject("accepted real labels claimed", lambda x: x.update(real_annotations_accepted=20))
reject("episode split verified", lambda x: x.update(episode_safe_splits_verified=True))
reject("training gate promoted", lambda x: x["training_readiness_gates"].update(G2_ground_truth_annotations="verified"))
reject("fake new inference", lambda x: x.update(additional_model_inferences=1))
reject("fake adapter training", lambda x: x.update(additional_adapter_training_steps=1))
reject("fake simulator action", lambda x: x.update(additional_simulator_actions=1))
reject("premature verifier completion", lambda x: x.update(independent_verification_completed=True))

for label, corrupted in negative_tests:
    try:
        verify(corrupted)
    except (AssertionError, ValueError, KeyError, TypeError):
        print("PASS rejected:", label)
    else:
        raise AssertionError(
            "CORRUPTED AUDIT ACCEPTED: " + label
        )

# ---------------------------------------------------
# 5. Final research-integrity checks.
# ---------------------------------------------------

verify(audit)

require(
    sha(form) == closure["original_form_sha256"],
    "University form changed during audit",
)

require(
    not git(
        "diff", "--name-only"
    ) and not git(
        "diff", "--cached", "--name-only"
    ),
    "Tracked research files changed during verification",
)

print()
print("Archived observation records: 5/5 PASS")
print("Research-source fingerprints: 9/9 PASS")
print("Static BDDL files: 10")
print("Static initialization files: 20")
print("Dataset-root file count: 0")
print(
    "Independent negative tests:",
    f"{len(negative_tests)}/{len(negative_tests)} PASS"
)
print("Verified expert demonstrations: 0")
print("Accepted real reasoning annotations: 0")
print("Training-readiness gates: 7/7 UNVERIFIED")
print("Additional inference/training/simulator actions: 0")
print("Original UESTC Word form: unchanged")
print("DAY 17 BLOCK 2 INDEPENDENT VERIFICATION: PASS")
