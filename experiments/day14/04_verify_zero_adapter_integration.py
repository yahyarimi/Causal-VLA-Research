"""
September 29 — Block 2 independent saved-artifact verification.

No pretrained checkpoint loading, model inference, training,
or simulator actions. Invalid-case tests modify in-memory copies.
"""

import copy
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.learned_state_adapter import ReasoningStateAdapter

BASELINE_PATH = ROOT / "outputs/day14/01_real_checkpoint_baseline.json"
REPORT_PATH = ROOT / "outputs/day14/03_zero_adapter_real_integration.json"

OBS_PATH = (
    ROOT / "outputs/day10/multistate_observations/task_00_state_00.npz"
)
NOISE_PATH = ROOT / "outputs/day12/noise_seed_20260925.npy"
WEIGHTS_PATH = (
    Path.home()
    / "msc_thesis/checkpoints/smolvla_libero/model.safetensors"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array):
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes()
    ).hexdigest()


def valid_hash(value):
    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{64}", value) is not None
    )


def action(value):
    result = np.asarray(value, dtype=np.float32)
    require(result.shape == (7,), "Incorrect first-action shape")
    require(np.isfinite(result).all(), "Non-finite action")
    return result


baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

with np.load(OBS_PATH, allow_pickle=False) as archive:
    instruction = str(archive["task_instruction"].item())

    obs_hashes = {
        name: sha256_array(archive[key])
        for name, key in {
            "agentview": "agentview_image",
            "wrist": "wrist_image",
            "position": "eef_position",
            "quaternion": "eef_quaternion",
            "gripper": "gripper_qpos",
        }.items()
    }

noise = np.load(NOISE_PATH, allow_pickle=False)

require(noise.shape == (1, 50, 32), "Invalid noise shape")
require(noise.dtype == np.float32, "Invalid noise dtype")
require(np.isfinite(noise).all(), "Invalid noise values")

source_fingerprints = {
    "observation_file_sha256": sha256_file(OBS_PATH),
    "noise_array_sha256": sha256_array(noise),
    "checkpoint_weights_sha256": sha256_file(WEIGHTS_PATH),
}

expected_ids = [
    "A_unmodified",
    "B_zero_initialized_adapter",
    "C_restored_unmodified",
]

expected_checks = {
    "normalized_actions_exactly_match_archived_baseline",
    "postprocessed_actions_exactly_match_archived_baseline",
    "all_preprocessed_tensor_fingerprints_equal",
    "all_language_token_fingerprints_equal",
    "zero_adapter_hook_invoked_exactly_once",
    "unmodified_runs_have_no_adapter_hook_calls",
    "hook_count_restored",
    "checkpoint_weight_file_unchanged",
    "in_memory_state_projection_unchanged",
}


def validate(candidate):
    require(
        candidate["schema_version"]
        == "day14_real_zero_adapter_integration_v1",
        "Incorrect report schema",
    )

    require(
        candidate["experiment"]
        == "real_pretrained_zero_adapter_identity",
        "Incorrect experiment name",
    )

    require(
        candidate["prior_baseline_report"] == str(BASELINE_PATH),
        "Incorrect baseline reference",
    )

    require(
        candidate["observation_path"] == str(OBS_PATH),
        "Incorrect observation source",
    )

    require(
        candidate["noise_path"] == str(NOISE_PATH),
        "Incorrect noise source",
    )

    require(
        candidate["checkpoint_path"] == baseline["checkpoint_path"],
        "Checkpoint reference mismatch",
    )

    for key, actual in source_fingerprints.items():
        require(
            candidate[key] == actual,
            "Source fingerprint mismatch: " + key,
        )

    require(
        candidate["observation_fingerprints"] == obs_hashes,
        "Observation array fingerprints differ",
    )

    require(
        obs_hashes == baseline["observation_fingerprints"],
        "Observation differs from Block 1",
    )

    require(
        candidate["noise_array_sha256"]
        == baseline["noise_array_sha256"],
        "Noise differs from Block 1",
    )

    require(
        candidate["original_instruction"]
        == instruction
        == baseline["original_instruction"],
        "Original instruction mismatch",
    )

    require(
        candidate["reasoning_compiled_into_task_text"] is False,
        "Compiled reasoning entered task text",
    )

    require(
        candidate["noise_seed"] == 20260925
        and candidate["noise_shape"] == [1, 50, 32],
        "Incorrect noise metadata",
    )

    require(
        candidate["device"] == "cpu"
        and candidate["autocast_dtype"] == "bfloat16",
        "Incorrect execution configuration",
    )

    require(
        candidate["adapter_hidden_size"] == 960,
        "Unexpected adapter hidden size",
    )

    require(
        candidate["adapter_embedding_dim"] == 16
        and candidate["adapter_vocabulary_sizes"] == [2, 3, 2, 3, 2]
        and candidate["reasoning_ids"] == [[0, 0, 0, 0, 0]],
        "Adapter configuration mismatch",
    )

    require(
        candidate["zero_adapter_output_verified"] is True,
        "Zero initialization not reported",
    )

    require(
        candidate["model_inferences"] == 3
        and candidate["adapter_training_steps"] == 0
        and candidate["simulator_actions"] == 0
        and candidate["reported_output_scope"] == "first_action_only",
        "Incorrect experimental scope",
    )

    records = candidate["records"]

    require(len(records) == 3, "Expected three conditions")

    require(
        [r["condition_id"] for r in records] == expected_ids,
        "Incorrect condition order or identity",
    )

    require(
        [r["adapter_attached_during_inference"] for r in records]
        == [False, True, False],
        "Incorrect adapter attachment record",
    )

    require(
        [r["hook_invocations"] for r in records] == [0, 1, 0],
        "Incorrect adapter-hook invocation count",
    )

    for r in records:
        require(
            r["active_instruction_tokens"] == 20,
            "Incorrect active instruction tokens",
        )

        require(
            r["language_token_sha256"]
            == baseline["records"][0]["language_token_sha256"],
            "Language token fingerprint mismatch",
        )

        require(
            isinstance(r["input_fingerprints"], dict)
            and bool(r["input_fingerprints"]),
            "Missing input fingerprints",
        )

        require(
            {
                "observation.state",
                "observation.language.tokens",
                "observation.language.attention_mask",
            }.issubset(r["input_fingerprints"]),
            "Missing required model-input fingerprints",
        )

        for key, fingerprint in r["input_fingerprints"].items():
            require(
                valid_hash(fingerprint["sha256"])
                and isinstance(fingerprint["shape"], list)
                and isinstance(fingerprint["dtype"], str),
                "Malformed tensor fingerprint: " + key,
            )

        for vector_key, hash_key in (
            ("normalized_first_action", "normalized_action_sha256"),
            ("postprocessed_first_action", "postprocessed_action_sha256"),
        ):
            vector = action(r[vector_key])

            require(
                sha256_array(vector) == r[hash_key],
                "Saved action fingerprint mismatch: " + vector_key,
            )

            reference = action(baseline["records"][0][vector_key])

            require(
                np.array_equal(vector, reference),
                "Action differs from Block 1: " + vector_key,
            )

        require(
            isinstance(r["inference_seconds"], (int, float))
            and np.isfinite(r["inference_seconds"])
            and r["inference_seconds"] > 0,
            "Invalid inference duration",
        )

    require(
        records[0]["input_fingerprints"]
        == records[1]["input_fingerprints"]
        == records[2]["input_fingerprints"],
        "Preprocessed inputs differ between conditions",
    )

    require(
        candidate["state_projection_sha256_before"]
        == candidate["state_projection_sha256_after"]
        and valid_hash(candidate["state_projection_sha256_before"]),
        "Recorded state-projection integrity mismatch",
    )

    checks = candidate["checks"]

    require(
        set(checks) == expected_checks,
        "Missing or unexpected acceptance checks",
    )

    # All expected checks are independently enforced above,
    # rather than relying on the saved flags alone.
    require(
        all(value is True for value in checks.values()),
        "Saved acceptance flags contain a failure",
    )

    require(
        candidate["all_checks_passed"] is True,
        "Aggregate acceptance status incorrect",
    )


def expect_rejection(name, modified):
    try:
        validate(modified)
    except ValueError as error:
        print(f"PASS rejected {name}: {error}")
        return

    raise AssertionError("INVALID REPORT ACCEPTED: " + name)


print("=" * 76)
print("SEPTEMBER 29 — INDEPENDENT ZERO-ADAPTER INTEGRATION AUDIT")
print("=" * 76)

validate(report)

print("PASS: original integration report independently verified")
print("PASS: observation, noise and checkpoint fingerprints")
print("PASS: A/B/C first actions match Block 1 exactly")
print("PASS: identical recorded preprocessed input fingerprints")
print("PASS: zero-adapter hook invoked exactly once")
print("PASS: recorded restoration and state-projection integrity")

# Recheck zero initialization without loading the full checkpoint.
torch.manual_seed(20260929)

adapter = ReasoningStateAdapter(
    vocab_sizes=(2, 3, 2, 3, 2),
    hidden_size=960,
    embedding_dim=16,
)

with torch.no_grad():
    delta = adapter(
        torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.long)
    )

require(delta.shape == (1, 960), "Adapter shape mismatch")
require(torch.count_nonzero(delta).item() == 0, "Adapter not zero")

print("PASS: independently reconstructed adapter outputs exact zero")

modified_noise = copy.deepcopy(report)
modified_noise["noise_array_sha256"] = "0" * 64
expect_rejection("modified noise fingerprint", modified_noise)

modified_action = copy.deepcopy(report)
modified_action["records"][1]["normalized_first_action"][0] += 0.1
expect_rejection("modified conditioned action", modified_action)

modified_hook = copy.deepcopy(report)
modified_hook["records"][1]["hook_invocations"] = 0
expect_rejection("missing adapter-hook invocation", modified_hook)

modified_input = copy.deepcopy(report)
modified_input["records"][1]["input_fingerprints"][
    "observation.state"
]["sha256"] = "0" * 64
expect_rejection("changed conditioned-model input", modified_input)

modified_flag = copy.deepcopy(report)
modified_flag["checks"][
    "zero_adapter_hook_invoked_exactly_once"
] = False
expect_rejection("falsified acceptance status", modified_flag)

print()
print("Independent artifact verification: PASS")
print("Negative/rejection tests: 5/5 PASS")
print("Additional full-checkpoint inferences: 0")
print("Adapter training steps: 0")
print("INDEPENDENT ZERO-ADAPTER INTEGRATION VERIFICATION: PASS")
