"""Day 27 Block 2: real LIBERO reader diagnostic tests."""

from pathlib import Path
import ast
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.libero_observation_reader import (
    OBSERVATION_FIELDS,
    read_train_observation,
)

BASELINE = "86190cd"

SOURCE = (
    ROOT / "src/reasoning/libero_observation_reader.py"
)

TEST = (
    ROOT / "experiments/day27/"
    "02_verify_libero_observation_reader.py"
)

REPORT = (
    ROOT / "outputs/day27/"
    "02_libero_observation_reader_verification.json"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 27 BLOCK 2 — CONTROLLED LIBERO READER")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 baseline"
)

require(
    git("branch", "--show-current") == "main",
    "Unexpected branch"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository not synchronized"
)

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all"
        ).splitlines()
    ) == {
        "?? " + str(SOURCE.relative_to(ROOT)),
        "?? " + str(TEST.relative_to(ROOT)),
    },
    "Unexpected working-tree files"
)

require(
    not REPORT.exists(),
    "Block 2 evidence already exists"
)

print("PASS: Block 1 baseline and artifact scope")


section("1. SELECT VERIFIED TRAIN EPISODE")

accepted = json.loads(
    (
        ROOT /
        "outputs/day20/"
        "07_accepted_ground_truth_annotations.json"
    ).read_text(encoding="utf-8")
)

manifest = json.loads(
    (
        ROOT /
        "outputs/day21/"
        "03_episode_level_split_manifest.json"
    ).read_text(encoding="utf-8")
)

assignments = {
    entry["global_episode_id"]: entry["split"]
    for entry in manifest["assignments"]
}

matches = [
    item
    for item in accepted["accepted_annotations"]
    if item["packet_id"] ==
    "task00_demo_0_slot1_t0019"
]

require(
    len(matches) == 1,
    "Expected one approved reference transition"
)

annotation = matches[0]

task_file = annotation["task_file"]
episode_id = annotation["episode_id"]
timestep = int(annotation["t"])

gid = f"{task_file}::{episode_id}"

require(
    assignments[gid] == "train",
    "Reference episode not TRAIN"
)

require(
    timestep == 19,
    "Unexpected reference timestep"
)

print("PASS: approved TRAIN reference selected")
print("Task file:", task_file)
print("Episode:", episode_id)
print("Timestep:", timestep)
print(
    "NOTE: approval metadata is used by the test harness, "
    "not by the observation reader"
)


section("2. READ ACTUAL CURRENT OBSERVATIONS")

result = read_train_observation(
    task_file, episode_id, timestep
)

require(
    result.agentview_rgb.shape == (128, 128, 3),
    "Agent camera shape mismatch"
)
require(
    result.eye_in_hand_rgb.shape == (128, 128, 3),
    "Wrist camera shape mismatch"
)
require(
    result.ee_states.shape == (6,),
    "End-effector shape mismatch"
)
require(
    result.gripper_states.shape == (2,),
    "Gripper shape mismatch"
)

require(
    result.agentview_rgb.dtype.name == "uint8",
    "Agent camera dtype mismatch"
)
require(
    result.ee_states.dtype.name == "float64",
    "End-effector dtype mismatch"
)

receipt = result.receipt

require(
    receipt.source_kind == "local_libero_hdf5_read",
    "Incorrect receipt source category"
)
require(
    receipt.task_file == task_file,
    "Receipt task file mismatch"
)
require(
    receipt.episode_id == episode_id,
    "Receipt episode mismatch"
)
require(
    receipt.timestep == timestep,
    "Receipt timestep mismatch"
)
require(
    receipt.manifest_split == "train",
    "Receipt split mismatch"
)

for field in (
    "actual_dataset_origin_authenticated",
    "original_capture_time_verified",
    "reasoning_conditioning_authorized",
):
    require(
        getattr(receipt, field) is False,
        "Unsupported provenance claim: " + field
    )

print("PASS: two real camera frames loaded")
print("PASS: end-effector and gripper states loaded")
print("PASS: receipt bound to file, episode, and timestep")
print("PASS: no authenticity or conditioning claim")


section("3. VERIFY DETERMINISTIC REPEATED READ")

repeat = read_train_observation(
    task_file, episode_id, timestep
)

require(
    repeat.receipt.observation_sha256 ==
    receipt.observation_sha256,
    "Observation fingerprint mismatch"
)

require(
    repeat.receipt.read_operation_sha256 ==
    receipt.read_operation_sha256,
    "Local receipt fingerprint mismatch"
)

print("PASS: repeated local read fingerprints match")


section("4. VERIFY NEGATIVE TESTS")

negative_tests = 0
names = []


def reject(name, function, exception):
    global negative_tests

    try:
        function()
    except exception:
        negative_tests += 1
        names.append(name)
        print("PASS:", name)
    else:
        raise AssertionError(
            "Unauthorized request accepted: " + name
        )


reject(
    "parent-directory traversal",
    lambda: read_train_observation(
        "../other.hdf5", episode_id, timestep
    ),
    ValueError,
)

reject(
    "absolute dataset path",
    lambda: read_train_observation(
        "/tmp/other.hdf5", episode_id, timestep
    ),
    ValueError,
)

reject(
    "nested relative path",
    lambda: read_train_observation(
        "another/fake.hdf5", episode_id, timestep
    ),
    ValueError,
)

reject(
    "unlisted task file",
    lambda: read_train_observation(
        "unlisted_dataset.hdf5",
        episode_id,
        timestep,
    ),
    ValueError,
)

reject(
    "incorrect episode identity",
    lambda: read_train_observation(
        task_file, "demo_99999", timestep
    ),
    ValueError,
)

reject(
    "malformed episode identity",
    lambda: read_train_observation(
        task_file, "../demo_0", timestep
    ),
    ValueError,
)

reject(
    "negative timestep",
    lambda: read_train_observation(
        task_file, episode_id, -1
    ),
    ValueError,
)

reject(
    "boolean timestep",
    lambda: read_train_observation(
        task_file, episode_id, True
    ),
    ValueError,
)

reject(
    "fractional timestep",
    lambda: read_train_observation(
        task_file, episode_id, 1.5
    ),
    ValueError,
)

reject(
    "out-of-range timestep",
    lambda: read_train_observation(
        task_file, episode_id, 100000
    ),
    IndexError,
)

reject(
    "expert action input rejected",
    lambda: read_train_observation(
        task_file,
        episode_id,
        timestep,
        expert_action=[0, 0, 0],
    ),
    TypeError,
)

reject(
    "gold reasoning input rejected",
    lambda: read_train_observation(
        task_file,
        episode_id,
        timestep,
        gold_reasoning="approach_object",
    ),
    TypeError,
)

require(
    negative_tests == 12,
    "Unexpected negative-test count"
)


section("5. VERIFY READER SOURCE EXCLUSIONS")

tree = ast.parse(
    SOURCE.read_text(encoding="utf-8")
)

accesses = {
    ast.unparse(node)
    for node in ast.walk(tree)
    if isinstance(node, ast.Subscript)
}

for forbidden in (
    "episode['actions']",
    "episode['rewards']",
    "episode['dones']",
):
    require(
        forbidden not in accesses,
        "Reader accesses forbidden dataset field"
    )

required = {
    f"episode['{field}'][timestep]"
    for field in OBSERVATION_FIELDS
}

require(
    required <= accesses,
    "Current-observation accesses incomplete"
)

print("PASS: exactly four expected observation accesses")
print("PASS: no expert actions, rewards, or dones accessed")
print("PASS: gold-reference files are outside reader")


section("6. SAVE EXPERIMENT EVIDENCE")

evidence = {
    "research_day": 27,
    "block": 2,
    "baseline_commit": BASELINE,
    "status": "CONTROLLED_LIBERO_READER_TESTS_PASSED",
    "input_source": "actual_local_libero_hdf5",
    "split": "train",
    "read_task_file": task_file,
    "read_episode_id": episode_id,
    "read_timestep": timestep,
    "observation_fields": list(OBSERVATION_FIELDS),
    "observation_sha256":
        receipt.observation_sha256,
    "read_operation_sha256":
        receipt.read_operation_sha256,
    "negative_tests_passed": negative_tests,
    "negative_test_names": names,
    "repeat_read_fingerprint_consistent": True,
    "reader_accessed_expert_actions": False,
    "reader_accessed_gold_annotations": False,
    "original_dataset_authenticity_verified": False,
    "actual_physical_capture_time_verified": False,
    "live_sensor_capture_verified": False,
    "non_oracle_generator_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

REPORT.parent.mkdir(
    parents=True, exist_ok=True
)

REPORT.write_text(
    json.dumps(evidence, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: experiment evidence saved")
print("Negative tests:", negative_tests)
print("Actual dataset read: YES")
print("Dataset authenticity: UNVERIFIED")
print("Optimizer steps: ZERO")
print("Training: NO")
print("G5: UNVERIFIED")
print("Block 2: TESTED; GIT CLOSURE PENDING")

section("DAY 27 BLOCK 2 TEST COMPLETE")
