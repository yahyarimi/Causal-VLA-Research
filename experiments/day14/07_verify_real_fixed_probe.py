"""
September 29 — Block 3 independent fixed-probe verification.

Independently verifies saved artifacts and reconstructs the small
deterministic untrained adapter.

Does not load the pretrained policy, perform model inference,
train the adapter, or execute simulator actions.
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

from src.reasoning.fixed_probe_adapter import (
    FACTUAL_PROBE_IDS,
    ENTITY_EDIT_PROBE_IDS,
    adapter_parameter_sha256,
    make_fixed_probe_adapter,
)

BASELINE_PATH = ROOT / "outputs/day14/01_real_checkpoint_baseline.json"
PREFLIGHT_PATH = ROOT / "outputs/day14/05_fixed_probe_adapter_preflight.json"
REPORT_PATH = ROOT / "outputs/day14/06_real_fixed_probe_inference.json"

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


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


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
    vector = np.asarray(value, dtype=np.float32).reshape(-1)

    require(vector.shape == (7,), "Invalid first-action shape")
    require(np.isfinite(vector).all(), "Non-finite first action")

    return vector


def action_l2(first, second):
    difference = (
        action(first).astype(np.float64)
        - action(second).astype(np.float64)
    )

    return float(np.linalg.norm(difference))


baseline = read_json(BASELINE_PATH)
preflight = read_json(PREFLIGHT_PATH)
report = read_json(REPORT_PATH)

with np.load(OBS_PATH, allow_pickle=False) as archive:
    instruction = str(archive["task_instruction"].item())

    observation_hashes = {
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

actual_observation_file_hash = sha256_file(OBS_PATH)
actual_noise_hash = sha256_array(noise)
actual_checkpoint_hash = sha256_file(WEIGHTS_PATH)

# Reconstruct the untrained adapter independently.
probe = make_fixed_probe_adapter(hidden_size=960)

actual_probe_hash = adapter_parameter_sha256(probe)

ids_a = torch.tensor([FACTUAL_PROBE_IDS], dtype=torch.long)
ids_b = torch.tensor([ENTITY_EDIT_PROBE_IDS], dtype=torch.long)

with torch.no_grad():
    delta_a = probe(ids_a)
    delta_b = probe(ids_b)

actual_delta_a_hash = sha256_array(delta_a.numpy())
actual_delta_b_hash = sha256_array(delta_b.numpy())

require(
    actual_probe_hash == preflight["adapter_parameter_sha256"],
    "Reconstructed probe differs from preflight",
)

require(
    actual_delta_a_hash == preflight["delta_a_sha256"],
    "Reconstructed adapter output A differs",
)

require(
    actual_delta_b_hash == preflight["delta_b_sha256"],
    "Reconstructed adapter output B differs",
)

require(
    torch.count_nonzero(delta_a).item() > 0,
    "Probe A has zero output",
)

require(
    not torch.equal(delta_a, delta_b),
    "One-field categorical edit does not change adapter output",
)

expected_ids = [
    "A_unmodified",
    "Z_zero_adapter",
    "P_fixed_probe_A",
    "Q_fixed_probe_B",
    "R_fixed_probe_A_repeat",
    "C_restored_unmodified",
]

expected_hook_counts = [0, 1, 1, 1, 1, 0]

expected_checks = {
    "baseline_zero_and_restored_exact_match",
    "fixed_probe_A_exact_repeat",
    "all_preprocessed_input_fingerprints_equal",
    "all_instruction_token_fingerprints_equal",
    "hook_invocations_correct",
    "noise_tensor_unchanged",
    "frozen_probe_parameters_unchanged",
    "in_memory_state_projection_unchanged",
    "checkpoint_weight_file_unchanged",
    "hook_count_restored",
    "probe_parameter_gradients_absent",
}


def validate(candidate):
    require(
        candidate["schema_version"] == "day14_real_fixed_probe_v1",
        "Incorrect experiment schema",
    )

    require(
        candidate["experiment"]
        == "untrained_real_policy_conditioning_probe",
        "Incorrect experiment type",
    )

    require(
        candidate["prior_baseline_report"] == str(BASELINE_PATH),
        "Incorrect baseline reference",
    )

    require(
        candidate["prior_probe_preflight"] == str(PREFLIGHT_PATH),
        "Incorrect preflight reference",
    )

    require(
        candidate["observation_path"] == str(OBS_PATH),
        "Incorrect observation path",
    )

    require(
        candidate["noise_path"] == str(NOISE_PATH),
        "Incorrect noise path",
    )

    require(
        candidate["checkpoint_path"] == baseline["checkpoint_path"],
        "Checkpoint reference mismatch",
    )

    require(
        candidate["observation_file_sha256"]
        == actual_observation_file_hash
        == baseline["observation_file_sha256"],
        "Observation-file fingerprint mismatch",
    )

    require(
        candidate["observation_fingerprints"]
        == observation_hashes
        == baseline["observation_fingerprints"],
        "Observation-array fingerprint mismatch",
    )

    require(
        candidate["noise_array_sha256"]
        == actual_noise_hash
        == baseline["noise_array_sha256"],
        "Archived noise fingerprint mismatch",
    )

    require(
        candidate["checkpoint_weights_sha256"]
        == actual_checkpoint_hash
        == baseline["checkpoint_weights_sha256"],
        "Checkpoint fingerprint mismatch",
    )

    require(
        candidate["original_instruction"]
        == instruction
        == baseline["original_instruction"],
        "Original instruction mismatch",
    )

    require(
        candidate["reasoning_compiled_into_task_text"] is False,
        "Compiled reasoning contaminated the instruction",
    )

    require(
        candidate["noise_seed"] == 20260925
        and candidate["noise_shape"] == [1, 50, 32],
        "Noise metadata mismatch",
    )

    require(
        candidate["device"] == "cpu"
        and candidate["autocast_dtype"] == "bfloat16",
        "Execution settings mismatch",
    )

    require(
        candidate["adapter_parameter_sha256_before"]
        == candidate["adapter_parameter_sha256_after"]
        == actual_probe_hash,
        "Frozen probe parameter fingerprint mismatch",
    )

    require(
        candidate["adapter_hidden_size"] == 960,
        "Incorrect adapter hidden dimension",
    )

    require(
        candidate["adapter_is_trained"] is False
        and candidate["adapter_training_steps"] == 0,
        "Untrained experiment incorrectly reported as trained",
    )

    require(
        candidate["reasoning_ids_a"] == list(FACTUAL_PROBE_IDS)
        and candidate["reasoning_ids_b"] == list(ENTITY_EDIT_PROBE_IDS),
        "Reasoning IDs differ from prespecified preflight",
    )

    require(
        candidate["changed_categorical_field"] == "e_t",
        "Incorrect changed-field label",
    )

    require(
        candidate["semantic_equivalence_independently_validated"] is False,
        "Unverified semantic validity incorrectly claimed",
    )

    require(
        candidate["model_inferences"] == 6
        and candidate["simulator_actions"] == 0
        and candidate["reported_output_scope"] == "first_action_only",
        "Incorrect experiment scope",
    )

    records = candidate["records"]

    require(len(records) == 6, "Expected six inference records")

    require(
        [item["condition_id"] for item in records] == expected_ids,
        "Condition identity/order mismatch",
    )

    require(
        [item["hook_invocations"] for item in records]
        == expected_hook_counts,
        "Adapter-hook invocation record mismatch",
    )

    require(
        [item["adapter_attached"] for item in records]
        == [False, True, True, True, True, False],
        "Adapter-attachment record mismatch",
    )

    expected_reasoning_ids = [
        None,
        [list(FACTUAL_PROBE_IDS)],
        [list(FACTUAL_PROBE_IDS)],
        [list(ENTITY_EDIT_PROBE_IDS)],
        [list(FACTUAL_PROBE_IDS)],
        None,
    ]

    require(
        [item["reasoning_ids"] for item in records]
        == expected_reasoning_ids,
        "Condition reasoning IDs are inconsistent",
    )

    reference = baseline["records"][0]

    for item in records:
        require(
            item["active_instruction_tokens"] == 20,
            "Unexpected active instruction-token count",
        )

        require(
            item["language_token_sha256"]
            == reference["language_token_sha256"],
            "Instruction-token fingerprint mismatch",
        )

        require(
            isinstance(item["inference_seconds"], (int, float))
            and np.isfinite(item["inference_seconds"])
            and item["inference_seconds"] > 0,
            "Invalid inference duration",
        )

        fingerprints = item["input_fingerprints"]

        require(
            isinstance(fingerprints, dict)
            and {
                "observation.state",
                "observation.language.tokens",
                "observation.language.attention_mask",
            }.issubset(fingerprints),
            "Missing required model-input fingerprints",
        )

        for name, fingerprint in fingerprints.items():
            require(
                valid_hash(fingerprint["sha256"])
                and isinstance(fingerprint["shape"], list)
                and isinstance(fingerprint["dtype"], str),
                "Invalid input fingerprint: " + name,
            )

        for vector_key, hash_key in (
            ("normalized_first_action", "normalized_action_sha256"),
            ("postprocessed_first_action", "postprocessed_action_sha256"),
        ):
            require(
                sha256_array(action(item[vector_key])) == item[hash_key],
                "Saved action fingerprint mismatch: " + vector_key,
            )

    a, z, p, q, r, c = records

    require(
        all(
            item["input_fingerprints"] == a["input_fingerprints"]
            for item in records
        ),
        "Preprocessed model inputs differ between conditions",
    )

    for key in (
        "normalized_first_action",
        "postprocessed_first_action",
    ):
        historical = action(reference[key])

        require(
            all(
                np.array_equal(action(item[key]), historical)
                for item in (a, z, c)
            ),
            "Baseline, zero-adapter, or restored action mismatch",
        )

        require(
            np.array_equal(action(p[key]), action(r[key])),
            "Fixed-probe exact-repeat mismatch",
        )

    require(
        candidate["state_projection_sha256_before"]
        == candidate["state_projection_sha256_after"]
        and valid_hash(candidate["state_projection_sha256_before"]),
        "Recorded state-projection integrity mismatch",
    )

    diagnostics = candidate["diagnostics"]

    calculated = {
        "normalized_probe_activation_l2": action_l2(
            p["normalized_first_action"],
            a["normalized_first_action"],
        ),
        "normalized_reasoning_id_change_l2": action_l2(
            q["normalized_first_action"],
            p["normalized_first_action"],
        ),
        "postprocessed_probe_activation_l2": action_l2(
            p["postprocessed_first_action"],
            a["postprocessed_first_action"],
        ),
        "postprocessed_reasoning_id_change_l2": action_l2(
            q["postprocessed_first_action"],
            p["postprocessed_first_action"],
        ),
    }

    for name, expected in calculated.items():
        require(
            np.isclose(
                diagnostics[name],
                expected,
                rtol=0,
                atol=1e-12,
            ),
            "Recomputed action metric mismatch: " + name,
        )

    require(
        diagnostics["probe_activation_sensitivity_observed"]
        is (calculated["normalized_probe_activation_l2"] > 0),
        "Incorrect adapter-activation sensitivity flag",
    )

    require(
        diagnostics["reasoning_id_sensitivity_observed"]
        is (calculated["normalized_reasoning_id_change_l2"] > 0),
        "Incorrect reasoning-ID sensitivity flag",
    )

    require(
        set(candidate["checks"]) == expected_checks,
        "Unexpected experimental-validity checks",
    )

    require(
        all(value is True for value in candidate["checks"].values()),
        "Recorded runtime acceptance check failed",
    )

    require(
        candidate["all_experimental_validity_checks_passed"] is True,
        "Aggregate validity status mismatch",
    )

    return calculated


def expect_rejection(name, modified):
    try:
        validate(modified)
    except ValueError as error:
        print(f"PASS rejected {name}: {error}")
        return

    raise AssertionError("INVALID REPORT ACCEPTED: " + name)


print("=" * 76)
print("SEPTEMBER 29 — INDEPENDENT REAL FIXED-PROBE VERIFICATION")
print("=" * 76)

metrics = validate(report)

print("PASS: original six-condition report")
print("PASS: observation, noise, checkpoint and baseline fingerprints")
print("PASS: independently reconstructed untrained adapter")
print("PASS: condition IDs, input fingerprints and hook records")
print("PASS: baseline restoration and exact fixed-probe repeat")
print("PASS: independently recomputed action metrics")

modified_action = copy.deepcopy(report)
modified_action["records"][3]["normalized_first_action"][0] += 0.1
expect_rejection("altered conditioned action", modified_action)

modified_metric = copy.deepcopy(report)
modified_metric["diagnostics"]["normalized_reasoning_id_change_l2"] += 0.1
expect_rejection("altered sensitivity measurement", modified_metric)

modified_ids = copy.deepcopy(report)
modified_ids["records"][3]["reasoning_ids"] = [
    list(FACTUAL_PROBE_IDS)
]
expect_rejection("incorrect one-field intervention", modified_ids)

modified_input = copy.deepcopy(report)
modified_input["records"][3]["input_fingerprints"][
    "observation.state"
]["sha256"] = "0" * 64
expect_rejection("changed input fingerprint", modified_input)

modified_probe = copy.deepcopy(report)
modified_probe["adapter_parameter_sha256_after"] = "0" * 64
expect_rejection("changed probe parameter fingerprint", modified_probe)

false_training = copy.deepcopy(report)
false_training["adapter_is_trained"] = True
expect_rejection("untrained probe mislabeled trained", false_training)

false_sensitivity = copy.deepcopy(report)
false_sensitivity["diagnostics"][
    "reasoning_id_sensitivity_observed"
] = False
expect_rejection("incorrect sensitivity status", false_sensitivity)

print()
for name, value in metrics.items():
    print(f"{name}: {value}")

print()
print("Independent saved-artifact verification: PASS")
print("Negative/rejection tests: 7/7 PASS")
print("Additional pretrained-model inferences: 0")
print("Additional adapter-training steps: 0")
print("INDEPENDENT REAL FIXED-PROBE VERIFICATION: PASS")
