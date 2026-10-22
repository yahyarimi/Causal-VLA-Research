"""Day 28 Block 2: descriptor-bound LIBERO source diagnostics."""

from pathlib import Path
from datetime import datetime
import errno
import json
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.libero_bound_source import (
    read_bound_train_sample,
    parse_problem_info,
)

BASELINE = "f0e2e80"

REPORT = ROOT / (
    "outputs/day28/02_bound_hdf5_source_verification.json"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 28 BLOCK 2 — DESCRIPTOR-BOUND SOURCE TESTS")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 baseline"
)

require(
    git("branch", "--show-current") == "main",
    "Unexpected Git branch"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization mismatch"
)

expected = {
    "?? src/reasoning/libero_bound_source.py",
    "?? experiments/day28/02_verify_bound_hdf5_source.py",
}

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    ) == expected,
    "Unexpected working-tree changes"
)

require(
    not REPORT.exists(),
    "Block 2 evidence already exists"
)

print("PASS: Block 1 Git baseline and artifact scope")


section("1. SELECT VERIFIED TRAIN TRANSITION")

previous = json.loads(
    (
        ROOT /
        "outputs/day27/02_libero_observation_reader_verification.json"
    ).read_text(encoding="utf-8")
)

task_file = previous["read_task_file"]
episode = previous["read_episode_id"]
timestep = previous["read_timestep"]

require(
    previous["split"] == "train",
    "Expected TRAIN transition"
)

print("Task file:", task_file)
print("Episode:", episode)
print("Timestep:", timestep)


section("2. VERIFY REAL DESCRIPTOR-BOUND HDF5 READ")

sample = read_bound_train_sample(
    task_file,
    episode,
    timestep,
)

obs = sample.observations
receipt = sample.receipt
metadata = sample.metadata_audit

require(
    obs.agentview_rgb.shape == (128, 128, 3),
    "Agent camera shape mismatch"
)

require(
    obs.eye_in_hand_rgb.shape == (128, 128, 3),
    "Wrist camera shape mismatch"
)

require(
    obs.ee_states.shape == (6,),
    "End-effector shape mismatch"
)

require(
    obs.gripper_states.shape == (2,),
    "Gripper shape mismatch"
)

require(
    receipt.split == "train",
    "Opened episode not TRAIN"
)

require(
    receipt.episode_id == episode
    and receipt.timestep == timestep,
    "Opened source identity mismatch"
)

require(
    receipt.device_id > 0 and receipt.inode > 0,
    "Opened file descriptor identity missing"
)

require(
    len(receipt.observation_sha256) == 64
    and len(receipt.receipt_sha256) == 64,
    "Invalid local read fingerprints"
)

print("PASS: actual LIBERO observations loaded")
print("PASS: opened file device/inode recorded")
print("PASS: current timestep and TRAIN split preserved")


section("3. VERIFY METADATA SEPARATION")

require(
    isinstance(metadata.language_instruction, str)
    and bool(metadata.language_instruction.strip()),
    "No HDF5 language instruction found"
)

for field in (
    "original_metadata_authenticated",
    "runtime_instruction_authenticated",
    "policy_instruction_authorized",
):
    require(
        getattr(metadata, field) is False,
        "Metadata was incorrectly authenticated"
    )

for field in (
    "acquisition_authenticated",
    "physical_capture_time_verified",
    "reasoning_conditioning_authorized",
):
    require(
        getattr(receipt, field) is False,
        "Dataset provenance incorrectly promoted"
    )

require(
    not hasattr(obs, "task")
    and not hasattr(obs, "action")
    and not hasattr(obs, "gold_reasoning"),
    "Instruction or forbidden labels entered observations"
)

print("HDF5 metadata instruction:", metadata.language_instruction)
print("PASS: metadata kept separate from observations")
print("PASS: metadata not authorized as runtime instruction")

accepted = json.loads(
    (
        ROOT /
        "outputs/day20/07_accepted_ground_truth_annotations.json"
    ).read_text(encoding="utf-8")
)

matches = [
    item for item in accepted["accepted_annotations"]
    if item["packet_id"] == "task00_demo_0_slot1_t0019"
]

require(len(matches) == 1, "Offline reference unavailable")

annotation_matches = (
    metadata.language_instruction
    == matches[0]["language_instruction"]
)

print(
    "Matches offline annotation text:",
    annotation_matches
)
print(
    "NOTE: text agreement does not authenticate runtime provenance"
)


section("4. VERIFY REPEATED SOURCE CONSISTENCY")

again = read_bound_train_sample(
    task_file,
    episode,
    timestep,
)

require(
    again.receipt == receipt,
    "Repeated opened-file receipt differs"
)

require(
    again.metadata_audit == metadata,
    "Repeated metadata inspection differs"
)

print("PASS: repeated descriptor-bound read consistent")


section("5. RUN NEGATIVE TESTS")

negative_tests = 0
negative_names = []


def reject(name, fn, error):
    global negative_tests

    try:
        fn()
    except error:
        negative_tests += 1
        negative_names.append(name)
        print("PASS:", name)
    else:
        raise AssertionError(
            "Invalid request was accepted: " + name
        )


reject(
    "parent-directory traversal",
    lambda: read_bound_train_sample(
        "../other.hdf5", episode, timestep
    ),
    ValueError,
)

reject(
    "absolute file path",
    lambda: read_bound_train_sample(
        "/tmp/fake.hdf5", episode, timestep
    ),
    ValueError,
)

reject(
    "nested file path",
    lambda: read_bound_train_sample(
        "nested/fake.hdf5", episode, timestep
    ),
    ValueError,
)

reject(
    "incorrect extension",
    lambda: read_bound_train_sample(
        "fake.txt", episode, timestep
    ),
    ValueError,
)

reject(
    "unlisted dataset file",
    lambda: read_bound_train_sample(
        "unlisted_demo.hdf5", episode, timestep
    ),
    ValueError,
)

reject(
    "invalid episode syntax",
    lambda: read_bound_train_sample(
        task_file, "../demo_0", timestep
    ),
    ValueError,
)

reject(
    "unlisted episode",
    lambda: read_bound_train_sample(
        task_file, "demo_99999", timestep
    ),
    ValueError,
)

reject(
    "negative timestep",
    lambda: read_bound_train_sample(
        task_file, episode, -1
    ),
    ValueError,
)

reject(
    "boolean timestep",
    lambda: read_bound_train_sample(
        task_file, episode, True
    ),
    ValueError,
)

reject(
    "fractional timestep",
    lambda: read_bound_train_sample(
        task_file, episode, 1.5
    ),
    ValueError,
)

reject(
    "out-of-range timestep",
    lambda: read_bound_train_sample(
        task_file, episode, 100000
    ),
    IndexError,
)

reject(
    "expert-action injection",
    lambda: read_bound_train_sample(
        task_file, episode, timestep,
        expert_action=[0, 0, 0]
    ),
    TypeError,
)

reject(
    "gold-reasoning injection",
    lambda: read_bound_train_sample(
        task_file, episode, timestep,
        gold_reasoning="approach"
    ),
    TypeError,
)

reject(
    "malformed problem_info JSON",
    lambda: parse_problem_info("{not-json"),
    ValueError,
)

reject(
    "non-object problem_info",
    lambda: parse_problem_info('["not-an-object"]'),
    ValueError,
)

reject(
    "missing metadata instruction",
    lambda: parse_problem_info('{"domain_name":"robosuite"}'),
    ValueError,
)

reject(
    "empty metadata instruction",
    lambda: parse_problem_info(
        '{"language_instruction": ""}'
    ),
    ValueError,
)

require(
    negative_tests == 17,
    "Expected seventeen negative tests"
)

print("PASS: all 17 negative tests completed")


section("6. VERIFY O_NOFOLLOW PLATFORM BEHAVIOR")

# Use a temporary directory, never the real dataset directory.

with tempfile.TemporaryDirectory() as temp:
    directory = Path(temp)

    target = directory / "target.bin"
    link = directory / "linked.hdf5"

    target.write_bytes(b"diagnostic-only")
    link.symlink_to(target)

    root_fd = os.open(
        directory,
        os.O_RDONLY
        | os.O_DIRECTORY
        | os.O_NOFOLLOW,
    )

    try:
        try:
            fd = os.open(
                link.name,
                os.O_RDONLY | os.O_NOFOLLOW,
                dir_fd=root_fd,
            )
        except OSError as exc:
            require(
                exc.errno == errno.ELOOP,
                "Unexpected symlink rejection error"
            )
        else:
            os.close(fd)
            raise AssertionError(
                "O_NOFOLLOW accepted a symbolic link"
            )
    finally:
        os.close(root_fd)

print("PASS: Linux final-component symlink rejection tested")
print("NOTE: this does not eliminate every filesystem race")


section("7. VERIFY SCIENTIFIC LIMITATIONS")

print("Descriptor-bound local HDF5 access: VERIFIED")
print("Local repeat-read consistency: VERIFIED")
print("HDF5 instruction metadata: IDENTIFIED")
print("Independent dataset authenticity: UNVERIFIED")
print("Physical capture time: UNVERIFIED")
print("Authenticated runtime instruction: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("Full SmolVLA model loaded: NO")
print("Training performed: NO")
print("Optimizer steps: ZERO")


section("8. SAVE EXPERIMENT EVIDENCE")

report = {
    "research_day": 28,
    "block": 2,
    "catchup_reporting_date": "2026-10-13",
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "BOUND_HDF5_SOURCE_TESTS_PASSED",
    "source_kind": "local_descriptor_bound_libero_hdf5",
    "task_file": task_file,
    "episode_id": episode,
    "timestep": timestep,
    "manifest_split": "train",
    "opened_file_device_id": receipt.device_id,
    "opened_file_inode": receipt.inode,
    "observation_sha256": receipt.observation_sha256,
    "receipt_sha256": receipt.receipt_sha256,
    "local_repeat_read_consistent": True,
    "metadata_instruction_present": True,
    "metadata_instruction_matches_offline_annotation":
        annotation_matches,
    "metadata_instruction_authenticated": False,
    "runtime_instruction_authenticated": False,
    "negative_tests_passed": negative_tests,
    "negative_test_names": negative_names,
    "os_nofollow_symlink_test_passed": True,
    "reader_accessed_expert_actions": False,
    "reader_accessed_gold_reasoning": False,
    "original_dataset_authenticated": False,
    "physical_capture_time_verified": False,
    "all_filesystem_races_eliminated": False,
    "non_oracle_generator_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "g6_status": "UNVERIFIED",
    "g7_status": "UNVERIFIED",
    "training_readiness": False,
}

REPORT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: Block 2 evidence saved")
print("Negative tests:", negative_tests)
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Block 2: TESTED; GIT CLOSURE PENDING")

section("DAY 28 BLOCK 2 TEST COMPLETE")
