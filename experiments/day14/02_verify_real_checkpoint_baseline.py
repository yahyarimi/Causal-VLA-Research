"""
September 29 — Independent real-checkpoint baseline verification.

Reopens source files and checks their fingerprints against the
saved report. Performs negative tests on in-memory report copies.

No model inference, adapter training, or simulator execution.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

REPORT_PATH = ROOT / "outputs/day14/01_real_checkpoint_baseline.json"
HISTORICAL_PATH = (
    ROOT / "outputs/day12/multiseed_seed20260925_state00.json"
)
OBS_PATH = (
    ROOT / "outputs/day10/multistate_observations/task_00_state_00.npz"
)
NOISE_PATH = ROOT / "outputs/day12/noise_seed_20260925.npy"
CHECKPOINT = Path.home() / "msc_thesis/checkpoints/smolvla_libero"
WEIGHTS_PATH = CHECKPOINT / "model.safetensors"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def sha256_array(value):
    return hashlib.sha256(
        np.ascontiguousarray(value).tobytes()
    ).hexdigest()


def action_vector(value):
    result = np.asarray(value, dtype=np.float32)

    require(result.shape == (7,), "Incorrect first-action shape")
    require(np.isfinite(result).all(), "Non-finite first action")

    return result


historical = json.loads(
    HISTORICAL_PATH.read_text(encoding="utf-8")
)

report = json.loads(
    REPORT_PATH.read_text(encoding="utf-8")
)

with np.load(OBS_PATH, allow_pickle=False) as archive:
    original_instruction = str(archive["task_instruction"].item())

    observation_fingerprints = {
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

require(noise.shape == (1, 50, 32), "Unexpected noise shape")
require(noise.dtype == np.float32, "Unexpected noise dtype")
require(np.isfinite(noise).all(), "Non-finite archived noise")

actual = {
    "observation_file_sha256": sha256_file(OBS_PATH),
    "observation_fingerprints": observation_fingerprints,
    "noise_file_sha256": sha256_file(NOISE_PATH),
    "noise_array_sha256": sha256_array(noise),
    "checkpoint_weights_sha256": sha256_file(WEIGHTS_PATH),
    "instruction_sha256": hashlib.sha256(
        original_instruction.encode("utf-8")
    ).hexdigest(),
}


def verify(candidate):
    require(
        candidate["schema_version"]
        == "day14_original_instruction_baseline_v1",
        "Incorrect report schema",
    )

    require(
        candidate["experiment"]
        == "real_pretrained_original_instruction_baseline",
        "Incorrect experiment type",
    )

    require(
        candidate["original_instruction"] == original_instruction,
        "Original instruction mismatch",
    )

    require(
        candidate["observation_path"] == str(OBS_PATH),
        "Observation path mismatch",
    )

    require(
        candidate["noise_path"] == str(NOISE_PATH),
        "Noise path mismatch",
    )

    require(
        candidate["checkpoint_path"] == str(CHECKPOINT),
        "Checkpoint path mismatch",
    )

    for key, expected_value in actual.items():
        require(
            candidate[key] == expected_value,
            "Independent fingerprint mismatch: " + key,
        )

    require(
        observation_fingerprints
        == historical["observation_fingerprints"],
        "Historical observation provenance mismatch",
    )

    require(
        actual["noise_array_sha256"]
        == historical["noise_sha256"],
        "Historical noise provenance mismatch",
    )

    require(
        candidate["noise_seed"] == 20260925
        and candidate["noise_shape"] == [1, 50, 32],
        "Noise metadata mismatch",
    )

    require(
        candidate["reasoning_compiled_into_task_text"] is False
        and candidate["reasoning_adapter_attached"] is False,
        "Contaminated original-instruction baseline",
    )

    require(
        candidate["device"] == "cpu"
        and candidate["autocast_dtype"] == "bfloat16",
        "Execution configuration mismatch",
    )

    require(
        candidate["inference_api"] == "SmolVLAPolicy.select_action"
        and candidate["reported_output_scope"] == "first_action_only",
        "Incorrect inference/output scope",
    )

    require(
        candidate["checkpoint_weights_unchanged"] is True,
        "Checkpoint integrity check failed",
    )

    require(
        candidate["model_inferences"] == 2
        and candidate["adapter_training_steps"] == 0
        and candidate["simulator_actions"] == 0,
        "Execution-scope mismatch",
    )

    require(
        candidate["comparison_to_old_compiled_prompt_performed"] is False,
        "Historical prompt comparison incorrectly claimed",
    )

    records = candidate["records"]

    require(len(records) == 2, "Expected exactly two records")
    require(
        [record["run_id"] for record in records] == [1, 2],
        "Incorrect run identifiers",
    )

    for record in records:
        token_count = record["active_instruction_tokens"]

        require(
            isinstance(token_count, int) and 0 < token_count <= 48,
            "Invalid active token count",
        )

        require(
            isinstance(record["language_token_sha256"], str)
            and len(record["language_token_sha256"]) == 64,
            "Invalid language-token fingerprint",
        )

        for value_key, hash_key in (
            ("normalized_first_action", "normalized_action_sha256"),
            ("postprocessed_first_action", "postprocessed_action_sha256"),
        ):
            vector = action_vector(record[value_key])

            require(
                sha256_array(vector) == record[hash_key],
                "Action fingerprint mismatch: " + value_key,
            )

        require(
            record["inference_seconds"] > 0,
            "Invalid inference duration",
        )

    first, second = records

    require(
        first["active_instruction_tokens"]
        == second["active_instruction_tokens"],
        "Instruction-token counts differ",
    )

    require(
        first["language_token_sha256"]
        == second["language_token_sha256"],
        "Instruction-token fingerprints differ",
    )

    require(
        candidate["token_hashes_match"] is True,
        "Reported token-repeat status mismatch",
    )

    for value_key, flag_key, l2_key in (
        (
            "normalized_first_action",
            "normalized_first_action_exact_repeat",
            "normalized_first_action_repeat_l2",
        ),
        (
            "postprocessed_first_action",
            "postprocessed_first_action_exact_repeat",
            "postprocessed_first_action_repeat_l2",
        ),
    ):
        first_action = action_vector(first[value_key])
        second_action = action_vector(second[value_key])

        require(
            np.array_equal(first_action, second_action),
            "First actions are not exactly repeated: " + value_key,
        )

        difference = first_action.astype(np.float64) - (
            second_action.astype(np.float64)
        )

        actual_l2 = float(np.linalg.norm(difference))

        require(
            candidate[flag_key] is True
            and candidate[l2_key] == actual_l2 == 0.0,
            "Reported repeat metrics are inconsistent: " + value_key,
        )


def expect_rejection(name, modified):
    try:
        verify(modified)
    except ValueError as error:
        print(f"PASS rejected {name}: {error}")
        return

    raise AssertionError("Invalid report accepted: " + name)


print("=" * 74)
print("SEPTEMBER 29 — INDEPENDENT BASELINE VERIFICATION")
print("=" * 74)

verify(report)

print("PASS: original report and independently recomputed file hashes")
print("PASS: archived observation and noise provenance")
print("PASS: checkpoint weight fingerprint")
print("PASS: original-instruction baseline configuration")
print("PASS: two exactly repeated first-action vectors")

incorrect_noise = copy.deepcopy(report)
incorrect_noise["noise_array_sha256"] = "0" * 64

expect_rejection("modified noise fingerprint", incorrect_noise)

incorrect_action = copy.deepcopy(report)
incorrect_action["records"][0]["normalized_first_action"][0] += 0.1

expect_rejection("modified action without matching hash", incorrect_action)

contaminated_baseline = copy.deepcopy(report)
contaminated_baseline["reasoning_adapter_attached"] = True

expect_rejection("adapter-contaminated baseline", contaminated_baseline)

incorrect_scope = copy.deepcopy(report)
incorrect_scope["reported_output_scope"] = "full_action_chunk"

expect_rejection("incorrect action-output scope", incorrect_scope)

print()
print("Independent source/hash checks: PASS")
print("Negative/rejection tests: 4/4 PASS")
print("Additional model inference: 0")
print("Additional adapter training: 0")
print("INDEPENDENT REAL-CHECKPOINT BASELINE VERIFICATION: PASS")
