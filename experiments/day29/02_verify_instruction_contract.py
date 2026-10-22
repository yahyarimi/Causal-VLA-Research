"""Day 29 Block 2: local observation-instruction consistency tests."""

from pathlib import Path
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.bound_instruction_contract import (
    _fingerprint_binding,
    read_local_observation_instruction,
    require_authenticated_runtime_instruction,
    verify_local_observation_instruction,
)
from src.reasoning.libero_bound_source import (
    _observation_digest,
)


BASELINE = "79845e1"

REPORT = (
    ROOT /
    "outputs/day29/02_instruction_contract_verification.json"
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


section("DAY 29 BLOCK 2 — INSTRUCTION CONSISTENCY CONTRACT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 commit"
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository not synchronized"
)

expected = {
    "?? src/reasoning/bound_instruction_contract.py",
    "?? experiments/day29/02_verify_instruction_contract.py",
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

print("PASS: Block 1 baseline and artifact scope verified")


section("1. SELECT REAL LIBERO TRAIN EPISODE")

previous = json.loads(
    (
        ROOT /
        "outputs/day29/01_instruction_provenance_audit.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"] ==
    "INSTRUCTION_PROVENANCE_AUDIT_PASSED",
    "Block 1 evidence incomplete"
)

task_file = previous["task_file"]
episode_id = previous["episode_id"]
timestep = previous["timestep"]

require(
    previous["split"] == "train",
    "Expected TRAIN source"
)

record = read_local_observation_instruction(
    task_file,
    episode_id,
    timestep,
)

print("PASS: actual TRAIN observation and metadata loaded")
print("Episode:", episode_id)
print("Timestep:", timestep)


section("2. VERIFY SAME-SOURCE LOCAL CONSISTENCY")

audit = verify_local_observation_instruction(record)

for key in (
    "same_opened_source_at_record_creation",
    "local_observation_consistency",
    "local_instruction_consistency",
    "local_episode_and_timestep_consistency",
):
    require(
        audit[key] is True,
        "Local consistency verification failed: " + key
    )

for key in (
    "independent_dataset_authenticated",
    "physical_capture_time_verified",
    "runtime_instruction_authenticated",
    "non_oracle_reasoning_generator_verified",
    "adapter_conditioning_authorized",
):
    require(
        audit[key] is False,
        "Unsupported authorization: " + key
    )

require(
    record.source_receipt.observation_sha256 ==
    previous["observation_sha256"],
    "Observation fingerprint differs from Block 1"
)

require(
    record.metadata_audit.problem_info_sha256 ==
    previous["problem_info_sha256"],
    "Metadata fingerprint differs from Block 1"
)

require(
    sha256(
        record.metadata_audit.language_instruction.encode("utf-8")
    ).hexdigest() == previous["instruction_sha256"],
    "Instruction fingerprint differs from Block 1"
)

print("PASS: observation and instruction came from one read")
print("PASS: fresh descriptor-bound reread agrees")
print("PASS: Block 1 fingerprints match")
print("PASS: runtime instruction remains unauthorized")


section("3. VERIFY REPEATED CONTRACT CONSISTENCY")

repeated = read_local_observation_instruction(
    task_file,
    episode_id,
    timestep,
)

require(
    repeated.source_receipt == record.source_receipt,
    "Repeated receipt inconsistent"
)

require(
    repeated.metadata_audit == record.metadata_audit,
    "Repeated instruction inconsistent"
)

require(
    repeated.local_binding_sha256 ==
    record.local_binding_sha256,
    "Repeated local binding fingerprint inconsistent"
)

print("PASS: repeated local contract record consistent")


section("4. TEST ALTERED INSTRUCTION AND OBSERVATIONS")

negative_tests = 0
negative_names = []


def reject(name, callback, errors):
    global negative_tests

    try:
        callback()
    except errors:
        negative_tests += 1
        negative_names.append(name)
        print("PASS:", name)
    else:
        raise AssertionError(
            "Invalid record accepted: " + name
        )


def altered_record(obs=None, metadata=None, receipt=None):
    return replace(
        record,
        observations=obs if obs is not None
        else record.observations,
        metadata_audit=metadata if metadata is not None
        else record.metadata_audit,
        source_receipt=receipt if receipt is not None
        else record.source_receipt,
    )


def forged_binding(candidate):
    return replace(
        candidate,
        local_binding_sha256=_fingerprint_binding(
            candidate.source_receipt,
            candidate.metadata_audit,
        ),
    )


metadata = record.metadata_audit
receipt = record.source_receipt
obs = record.observations

modified_instruction = replace(
    metadata,
    language_instruction="move the red bowl",
)

reject(
    "substituted instruction",
    lambda: verify_local_observation_instruction(
        altered_record(metadata=modified_instruction)
    ),
    ValueError,
)

reject(
    "substituted instruction with recomputed binding",
    lambda: verify_local_observation_instruction(
        forged_binding(
            altered_record(metadata=modified_instruction)
        )
    ),
    ValueError,
)

reject(
    "forged metadata digest",
    lambda: verify_local_observation_instruction(
        altered_record(
            metadata=replace(
                metadata,
                problem_info_sha256="0" * 64,
            )
        )
    ),
    ValueError,
)

reject(
    "forged metadata digest with recomputed binding",
    lambda: verify_local_observation_instruction(
        forged_binding(
            altered_record(
                metadata=replace(
                    metadata,
                    problem_info_sha256="0" * 64,
                )
            )
        )
    ),
    ValueError,
)


def alter_camera(camera):
    changed = np.array(camera, copy=True)
    changed[0, 0, 0] ^= 1
    return changed


reject(
    "substituted agent camera",
    lambda: verify_local_observation_instruction(
        altered_record(
            obs=replace(
                obs,
                agentview_rgb=alter_camera(
                    obs.agentview_rgb
                ),
            )
        )
    ),
    ValueError,
)

reject(
    "substituted wrist camera",
    lambda: verify_local_observation_instruction(
        altered_record(
            obs=replace(
                obs,
                eye_in_hand_rgb=alter_camera(
                    obs.eye_in_hand_rgb
                ),
            )
        )
    ),
    ValueError,
)

reject(
    "altered end-effector state",
    lambda: verify_local_observation_instruction(
        altered_record(
            obs=replace(
                obs,
                ee_states=np.array(
                    obs.ee_states, copy=True
                ) + 0.5,
            )
        )
    ),
    ValueError,
)

reject(
    "altered gripper state",
    lambda: verify_local_observation_instruction(
        altered_record(
            obs=replace(
                obs,
                gripper_states=np.array(
                    obs.gripper_states, copy=True
                ) + 0.5,
            )
        )
    ),
    ValueError,
)


section("5. TEST FORGED SOURCE IDENTITIES")

reject(
    "substituted episode identity",
    lambda: verify_local_observation_instruction(
        altered_record(
            receipt=replace(
                receipt,
                episode_id="demo_99999",
            )
        )
    ),
    ValueError,
)

reject(
    "substituted timestep",
    lambda: verify_local_observation_instruction(
        altered_record(
            receipt=replace(
                receipt,
                timestep=100000,
            )
        )
    ),
    ValueError,
)

reject(
    "substituted TRAIN split",
    lambda: verify_local_observation_instruction(
        altered_record(
            receipt=replace(
                receipt,
                split="test",
            )
        )
    ),
    PermissionError,
)

reject(
    "substituted file identity",
    lambda: verify_local_observation_instruction(
        altered_record(
            receipt=replace(
                receipt,
                inode=receipt.inode + 1,
            )
        )
    ),
    ValueError,
)

reject(
    "substituted source receipt digest",
    lambda: verify_local_observation_instruction(
        altered_record(
            receipt=replace(
                receipt,
                receipt_sha256="0" * 64,
            )
        )
    ),
    ValueError,
)

reject(
    "substituted local binding digest",
    lambda: verify_local_observation_instruction(
        replace(
            record,
            local_binding_sha256="0" * 64,
        )
    ),
    ValueError,
)

reject(
    "unsupported contract version",
    lambda: verify_local_observation_instruction(
        replace(
            record,
            contract_version="unknown_version",
        )
    ),
    ValueError,
)


section("6. TEST SELF-CONSISTENT FORGED OBSERVATIONS")

forged_obs = replace(
    obs,
    agentview_rgb=alter_camera(obs.agentview_rgb),
)

forged_arrays = (
    forged_obs.agentview_rgb,
    forged_obs.eye_in_hand_rgb,
    forged_obs.ee_states,
    forged_obs.gripper_states,
)

forged_obs_sha = _observation_digest(forged_arrays)

receipt_fields = {
    "task_file": receipt.task_file,
    "episode_id": receipt.episode_id,
    "timestep": receipt.timestep,
    "split": receipt.split,
    "device_id": receipt.device_id,
    "inode": receipt.inode,
    "file_size": receipt.file_size,
    "file_mtime_ns": receipt.file_mtime_ns,
    "observation_sha256": forged_obs_sha,
}

forged_receipt_sha = sha256(
    json.dumps(
        receipt_fields,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()

fully_forged_receipt = replace(
    receipt,
    observation_sha256=forged_obs_sha,
    receipt_sha256=forged_receipt_sha,
)

fully_forged = forged_binding(
    altered_record(
        obs=forged_obs,
        receipt=fully_forged_receipt,
    )
)

reject(
    "self-consistent forged observation and receipt",
    lambda: verify_local_observation_instruction(
        fully_forged
    ),
    ValueError,
)

print("PASS: forged hashes do not establish source authority")


section("7. TEST INVALID METADATA AND LEAKAGE ATTEMPTS")

reject(
    "unexpected metadata source",
    lambda: verify_local_observation_instruction(
        altered_record(
            metadata=replace(
                metadata,
                metadata_source="externally_authenticated",
            )
        )
    ),
    ValueError,
)

reject(
    "false runtime instruction authorization flag",
    lambda: verify_local_observation_instruction(
        altered_record(
            metadata=replace(
                metadata,
                runtime_instruction_authenticated=True,
            )
        )
    ),
    PermissionError,
)

reject(
    "incorrect camera dtype",
    lambda: verify_local_observation_instruction(
        altered_record(
            obs=replace(
                obs,
                agentview_rgb=obs.agentview_rgb.astype(
                    np.float32
                ),
            )
        )
    ),
    ValueError,
)

reject(
    "incorrect robot-state shape",
    lambda: verify_local_observation_instruction(
        altered_record(
            obs=replace(
                obs,
                ee_states=np.zeros(7, dtype=np.float64),
            )
        )
    ),
    ValueError,
)

reject(
    "gold reasoning injection",
    lambda: read_local_observation_instruction(
        task_file,
        episode_id,
        timestep,
        gold_reasoning="approach object",
    ),
    TypeError,
)

reject(
    "expert action injection",
    lambda: read_local_observation_instruction(
        task_file,
        episode_id,
        timestep,
        expert_action=[0, 0, 0],
    ),
    TypeError,
)

reject(
    "future observation injection",
    lambda: read_local_observation_instruction(
        task_file,
        episode_id,
        timestep,
        next_observation=[0, 0],
    ),
    TypeError,
)

reject(
    "caller task override",
    lambda: read_local_observation_instruction(
        task_file,
        episode_id,
        timestep,
        task="different instruction",
    ),
    TypeError,
)

reject(
    "unauthorized runtime instruction access",
    lambda: require_authenticated_runtime_instruction(
        record
    ),
    PermissionError,
)

require(
    negative_tests == 25,
    "Expected twenty-five negative tests"
)


section("8. VERIFY RESEARCH RESTRICTIONS")

require(
    record.metadata_audit.policy_instruction_authorized
    is False,
    "Diagnostic instruction was authorized"
)

require(
    record.source_receipt.reasoning_conditioning_authorized
    is False,
    "Reasoning conditioning prematurely authorized"
)

require(
    not hasattr(record.observations, "actions")
    and not hasattr(record.observations, "gold_reasoning"),
    "Forbidden supervision entered observation contract"
)

print("PASS: diagnostic metadata remains separate")
print("PASS: inference authorization remains DENIED")
print("PASS: no expert actions or gold reasoning used")
print("Full SmolVLA model loaded: NO")
print("Training performed: NO")
print("Optimizer steps: ZERO")


section("9. SAVE BLOCK 2 RESEARCH EVIDENCE")

report = {
    "research_day": 29,
    "block": 2,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "LOCAL_INSTRUCTION_CONTRACT_TESTS_PASSED",
    "source_kind": "descriptor_bound_local_libero_hdf5",
    "task_file": task_file,
    "episode_id": episode_id,
    "timestep": timestep,
    "split": "train",
    "source_observation_sha256":
        record.source_receipt.observation_sha256,
    "problem_info_sha256":
        record.metadata_audit.problem_info_sha256,
    "local_binding_sha256": record.local_binding_sha256,
    "observation_and_metadata_same_opened_source": True,
    "fresh_local_reread_consistent": True,
    "negative_tests_passed": negative_tests,
    "negative_test_names": negative_names,
    "forged_observation_receipt_rejected": True,
    "forged_instruction_binding_rejected": True,
    "expert_actions_accessed": False,
    "gold_reasoning_accessed": False,
    "future_observations_accessed": False,
    "independent_dataset_authenticated": False,
    "physical_capture_time_verified": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_integration_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "g5_status": "UNVERIFIED",
    "g6_status": "UNVERIFIED",
    "g7_status": "UNVERIFIED",
}

REPORT.parent.mkdir(parents=True, exist_ok=True)

REPORT.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: Block 2 research evidence saved")
print("Negative tests:", negative_tests)
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Block 2: TESTED; GIT CLOSURE PENDING")

section("DAY 29 BLOCK 2 TEST COMPLETE")
