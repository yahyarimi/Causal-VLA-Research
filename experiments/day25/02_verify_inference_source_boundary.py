"""Day 25 Block 2: test inference-source boundary without training."""

from pathlib import Path
import copy
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from src.reasoning.inference_source_boundary import (
    InferenceSourceBoundary,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def expect_rejection(label, batch, error_type, *, supplied_ids=None):
    try:
        if supplied_ids is not None:
            InferenceSourceBoundary.require_reasoning_conditioning(
                batch, reasoning_ids=supplied_ids
            )
        else:
            InferenceSourceBoundary.audit_current_input_schema(batch)
    except error_type:
        print("PASS:", label)
        return

    raise AssertionError("Unsafe input accepted: " + label)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


print("=" * 66)
print("DAY 25 BLOCK 2 — INFERENCE SOURCE BOUNDARY")
print("=" * 66)

require(
    git("rev-parse", "--short", "HEAD") == "e754530",
    "Unexpected Block 1 baseline"
)

require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Git synchronization mismatch"
)

require(
    git("branch", "--show-current") == "main",
    "Unexpected Git branch"
)

print("PASS: Block 1 baseline verified")


print("\n1. CHECK STRUCTURALLY VALID CURRENT-INPUT CANDIDATE")

batch = {
    "observation.images.image": torch.zeros(1, 3, 64, 64),
    "observation.images.image2": torch.zeros(1, 3, 64, 64),
    "observation.state": torch.zeros(1, 8),
    "task": ["pick up the black bowl"],
}

decision = InferenceSourceBoundary.audit_current_input_schema(batch)

require(decision.input_schema_verified is True,
        "Input schema not verified")

require(decision.temporal_provenance_verified is False,
        "Temporal provenance incorrectly verified")

require(decision.reasoning_source_verified is False,
        "Reasoning source incorrectly verified")

require(decision.adapter_conditioning_authorized is False,
        "Adapter incorrectly authorized")

require(decision.reasoning_ids is None,
        "Reasoning IDs unexpectedly generated")

print("PASS: current-input schema accepted")
print("PASS: temporal provenance not assumed")
print("PASS: reasoning generation not fabricated")
print("PASS: adapter conditioning denied")


print("\n2. VERIFY NEGATIVE CASES")

negative_tests = 0

bad = dict(batch)
bad["reasoning"] = ["gold_annotation"]
expect_rejection("gold reasoning field rejected", bad, ValueError)
negative_tests += 1

bad = dict(batch)
bad["next_observation"] = torch.zeros(1, 8)
expect_rejection("future observation rejected", bad, ValueError)
negative_tests += 1

bad = dict(batch)
bad["expert_action"] = torch.zeros(1, 7)
expect_rejection("expert action rejected", bad, ValueError)
negative_tests += 1

bad = dict(batch)
bad["validation_label"] = "approach_object"
expect_rejection("held-out label rejected", bad, ValueError)
negative_tests += 1

bad = dict(batch)
bad["observation.state"] = torch.zeros(1, 7, dtype=torch.int64)
expect_rejection("invalid state dtype rejected", bad, TypeError)
negative_tests += 1

bad = dict(batch)
bad["observation.images.image"] = torch.zeros(2, 3, 64, 64)
expect_rejection("batch mismatch rejected", bad, ValueError)
negative_tests += 1

bad = dict(batch)
bad["task"] = [""]
expect_rejection("empty task rejected", bad, ValueError)
negative_tests += 1

bad = dict(batch)
bad["observation.state"] = torch.tensor(
    [[float("nan")] + [0.0] * 7]
)
expect_rejection("nonfinite state rejected", bad, ValueError)
negative_tests += 1

expect_rejection(
    "direct adapter IDs rejected",
    batch,
    PermissionError,
    supplied_ids=torch.zeros(1, 5, dtype=torch.long),
)
negative_tests += 1

try:
    InferenceSourceBoundary.require_reasoning_conditioning(batch)
except PermissionError:
    print("PASS: absent reasoning generator triggers abstention")
    negative_tests += 1
else:
    raise AssertionError("Missing generator did not trigger abstention")

require(negative_tests == 10, "Negative tests incomplete")


print("\n3. VERIFY SCIENTIFIC BOUNDARY")

print("Valid input schema does NOT prove sensor authenticity")
print("Valid input schema does NOT prove temporal alignment")
print("No predicted reasoning labels were generated")
print("No gold annotations were read")
print("No inference-time adapter conditioning was authorized")


print("\n4. SAVE EXPERIMENT EVIDENCE")

report = {
    "research_day": 25,
    "block": 2,
    "baseline_commit": "e754530",
    "status": "DENY_BY_DEFAULT_INTERFACE_TESTS_PASSED",
    "current_input_schema_verified": True,
    "negative_tests_passed": negative_tests,
    "temporal_provenance_verified": False,
    "sensor_origin_authenticated": False,
    "validated_non_oracle_generator_present": False,
    "reasoning_predictions_generated": False,
    "gold_annotations_accessed": False,
    "adapter_conditioning_authorized": False,
    "reasoning_ids": None,
    "policy_baseline_inference_tested": False,
    "full_smolvla_model_loaded": False,
    "compute_device": "cpu",
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

path = ROOT / "outputs/day25/02_inference_source_boundary.json"

require(not path.exists(), "Evidence output already exists")

path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: Block 2 experiment evidence saved")
print("Negative tests:", negative_tests)
print("Training: NO")
print("Optimizer steps: ZERO")
print("G5: UNVERIFIED")
print("Block 2: TESTED; GIT CLOSURE PENDING")
