"""Day 26 Block 2: temporal-consistency negative tests."""

from pathlib import Path
from dataclasses import replace
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from src.reasoning.temporal_provenance import (
    TemporalProvenanceBoundary,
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
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)


section("DAY 26 BLOCK 2 — TEMPORAL PROVENANCE PROTOCOL")

require(
    git("rev-parse", "--short", "HEAD") == "bcfbbf9",
    "Unexpected Block 1 baseline"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization mismatch"
)

require(
    git("branch", "--show-current") == "main",
    "Unexpected branch"
)

expected_files = {
    "?? src/reasoning/temporal_provenance.py",
    "?? experiments/day26/02_verify_temporal_provenance.py",
}

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all"
        ).splitlines()
    ) == expected_files,
    "Unexpected working-tree changes"
)

print("PASS: Block 1 baseline and artifact scope")


section("1. TEST MATCHING SELF-ATTESTED INPUTS")

batch = {
    "observation.images.image": torch.zeros(
        1, 3, 32, 32
    ),
    "observation.images.image2": torch.ones(
        1, 3, 32, 32
    ),
    "observation.state": torch.zeros(1, 8),
    "task": ["pick up the black bowl"],
}

episode = "test_episode_0"
timestep = 19

boundary = TemporalProvenanceBoundary

stamps = boundary.make_untrusted_claims(
    batch,
    episode_id=episode,
    timestep=timestep,
)

decision = boundary.audit_declared_alignment(
    batch,
    stamps,
    claimed_episode_id=episode,
    claimed_timestep=timestep,
)

require(decision.schema_verified is True,
        "Input schema not verified")
require(decision.declared_alignment_consistent is True,
        "Declared alignment failed")
require(decision.payload_integrity_consistent is True,
        "Payload fingerprint failed")
require(decision.sensor_origin_authenticated is False,
        "Sensor origin incorrectly authenticated")
require(decision.actual_timestep_verified is False,
        "Actual timestep incorrectly verified")
require(decision.reasoning_source_verified is False,
        "Reasoning source incorrectly verified")
require(decision.adapter_conditioning_authorized is False,
        "Adapter incorrectly authorized")

print("PASS: declared alignment consistent")
print("PASS: input fingerprints consistent")
print("PASS: actual temporal origin remains UNVERIFIED")


section("2. VERIFY TEMPORAL AND PAYLOAD NEGATIVE TESTS")

negative_tests = 0

def reject(name, action, error_type):
    global negative_tests

    try:
        action()
    except error_type:
        negative_tests += 1
        print("PASS:", name)
    else:
        raise AssertionError("Invalid input accepted: " + name)


def audit(candidate_batch=batch, candidate_stamps=stamps):
    return boundary.audit_declared_alignment(
        candidate_batch,
        candidate_stamps,
        claimed_episode_id=episode,
        claimed_timestep=timestep,
    )


def altered(stamp_role, **changes):
    modified = dict(stamps)
    modified[stamp_role] = replace(
        modified[stamp_role], **changes
    )
    return modified


role = "observation.images.image"

reject(
    "future timestep",
    lambda: audit(candidate_stamps=altered(
        role, timestep=timestep + 1
    )),
    ValueError,
)

reject(
    "stale timestep",
    lambda: audit(candidate_stamps=altered(
        role, timestep=timestep - 1
    )),
    ValueError,
)

reject(
    "cross-episode camera",
    lambda: audit(candidate_stamps=altered(
        role, episode_id="another_episode"
    )),
    ValueError,
)

reject(
    "incorrect input role",
    lambda: audit(candidate_stamps=altered(
        role, role="expert_action"
    )),
    ValueError,
)

reject(
    "tampered frame digest",
    lambda: audit(candidate_stamps=altered(
        role, payload_sha256="0" * 64
    )),
    ValueError,
)

changed = dict(batch)
changed["observation.state"] = torch.ones(1, 8)

reject(
    "modified robot-state payload",
    lambda: audit(candidate_batch=changed),
    ValueError,
)

changed = dict(batch)
changed["task"] = ["place the bowl elsewhere"]

reject(
    "changed task instruction",
    lambda: audit(candidate_batch=changed),
    ValueError,
)

changed = dict(batch)
changed["next_observation"] = torch.zeros(1, 8)

reject(
    "future-observation injection",
    lambda: audit(candidate_batch=changed),
    ValueError,
)

changed = dict(batch)
changed["expert_action"] = torch.zeros(1, 7)

reject(
    "expert-action injection",
    lambda: audit(candidate_batch=changed),
    ValueError,
)

changed = dict(batch)
changed["gold_reasoning"] = ["approach_object"]

reject(
    "gold-reasoning injection",
    lambda: audit(candidate_batch=changed),
    ValueError,
)

modified_stamps = dict(stamps)
del modified_stamps["task"]

reject(
    "missing task stamp",
    lambda: audit(candidate_stamps=modified_stamps),
    ValueError,
)

reject(
    "invalid claimed timestep",
    lambda: boundary.audit_declared_alignment(
        batch,
        stamps,
        claimed_episode_id=episode,
        claimed_timestep=True,
    ),
    ValueError,
)

reject(
    "unauthorized reasoning IDs",
    lambda: boundary.require_authorized_reasoning(
        batch,
        stamps,
        claimed_episode_id=episode,
        claimed_timestep=timestep,
        reasoning_ids=torch.zeros(
            1, 5, dtype=torch.long
        ),
    ),
    PermissionError,
)

reject(
    "missing reasoning generator",
    lambda: boundary.require_authorized_reasoning(
        batch,
        stamps,
        claimed_episode_id=episode,
        claimed_timestep=timestep,
    ),
    PermissionError,
)

require(
    negative_tests == 14,
    "Negative test count mismatch"
)


section("3. RECORD SCIENTIFIC LIMITATIONS")

print("Declared frame alignment: CONSISTENT")
print("Payload fingerprint consistency: VERIFIED")
print("Authenticated sensor source: UNVERIFIED")
print("Actual current timestep: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")

print(
    "NOTE: A caller can forge both metadata and payload hashes; "
    "these tests do not authenticate real capture provenance."
)


section("4. SAVE EXPERIMENT EVIDENCE")

report = {
    "research_day": 26,
    "block": 2,
    "baseline_commit": "bcfbbf9",
    "status": "TEMPORAL_CONSISTENCY_TESTS_PASSED",
    "negative_tests_passed": negative_tests,
    "declared_alignment_consistent": True,
    "payload_fingerprints_consistent": True,
    "sensor_source_authenticated": False,
    "actual_timestep_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "adapter_conditioning_authorized": False,
    "self_attested_metadata_only": True,
    "input_source": "synthetic_test_tensors",
    "gold_annotations_accessed": False,
    "expert_future_actions_accessed": False,
    "full_model_loaded": False,
    "gpu_execution_required": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

path = ROOT / (
    "outputs/day26/02_temporal_provenance_verification.json"
)

require(
    not path.exists(),
    "Block 2 evidence already exists"
)

path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: temporal protocol evidence saved")
print("Negative tests:", negative_tests)
print("Training: NO")
print("Optimizer steps: ZERO")
print("G5: UNVERIFIED")
print("Block 2: TESTED; GIT CLOSURE PENDING")

section("DAY 26 BLOCK 2 TEST COMPLETE")
