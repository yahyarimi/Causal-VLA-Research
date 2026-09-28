"""
September 29 — Block 3.

Actual pretrained SmolVLA technical conditioning-sensitivity test.

Uses a deterministic UNTRAINED nonzero reasoning adapter.
No adapter optimization, simulator actions, or semantic validity claims.

Six conditions:
 A: unmodified pretrained policy
 Z: zero-initialized adapter
 P: fixed nonzero adapter, categorical IDs A
 Q: same adapter, categorical IDs B (one field changed)
 R: exact repeat of P
 C: restored unmodified policy
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
sys.path.insert(0, str(ROOT))

CHECKPOINT = HOME / "msc_thesis/checkpoints/smolvla_libero"
BACKBONE = HOME / "msc_thesis/checkpoints/smolvlm_backbone_assets"
RUNTIME = HOME / "msc_thesis/checkpoints/smolvla_cpu_processors"

OBS_PATH = (
    ROOT / "outputs/day10/multistate_observations/task_00_state_00.npz"
)
NOISE_PATH = ROOT / "outputs/day12/noise_seed_20260925.npy"

BASELINE_PATH = ROOT / "outputs/day14/01_real_checkpoint_baseline.json"
PREFLIGHT_PATH = ROOT / "outputs/day14/05_fixed_probe_adapter_preflight.json"

DESTINATION = ROOT / "outputs/day14/06_real_fixed_probe_inference.json"

from src.reasoning.libero_task0_conditions import (
    FACTUAL_CONDITION,
    INSTRUCTION,
)

from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
    inject_reasoning_at_state_projection,
)

from src.reasoning.fixed_probe_adapter import (
    FACTUAL_PROBE_IDS,
    ENTITY_EDIT_PROBE_IDS,
    VOCAB_SIZES,
    EMBEDDING_DIM,
    adapter_parameter_sha256,
    make_fixed_probe_adapter,
)

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import (
    make_env_pre_post_processors,
    preprocess_observation,
)
from lerobot.envs.configs import LiberoEnv
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def sha256_array(value):
    return hashlib.sha256(
        np.ascontiguousarray(value).tobytes()
    ).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def tensor_sha256(tensor):
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(
        value.view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def tensor_fingerprint(tensor):
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "sha256": tensor_sha256(tensor),
    }


def parameter_sha256(module):
    digest = hashlib.sha256()

    for name, parameter in module.named_parameters():
        value = parameter.detach().cpu().contiguous()

        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(value.view(torch.uint8).numpy().tobytes())

    return digest.hexdigest()


def action_array(value):
    result = np.asarray(value, dtype=np.float32).reshape(-1)

    if result.shape != (7,) or not np.isfinite(result).all():
        raise ValueError("Invalid seven-dimensional first action.")

    return result


def action_l2(a, b):
    difference = (
        action_array(a).astype(np.float64)
        - action_array(b).astype(np.float64)
    )
    return float(np.linalg.norm(difference))


def save_json_atomic(path, report):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


print("=" * 76)
print("SEPTEMBER 29 — REAL FIXED-PROBE CONDITIONING EXPERIMENT")
print("=" * 76)

if DESTINATION.exists():
    raise FileExistsError(
        f"Existing result will not be overwritten: {DESTINATION}"
    )

torch.set_num_threads(4)

baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
preflight = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))

assert baseline["normalized_first_action_exact_repeat"] is True
assert baseline["reasoning_adapter_attached"] is False

assert preflight["schema_version"] == "day14_fixed_probe_preflight_v1"
assert preflight["checkpoint_loaded"] is False
assert preflight["adapter_training_steps"] == 0
assert preflight["reasoning_ids_a"] == list(FACTUAL_PROBE_IDS)
assert preflight["reasoning_ids_b"] == list(ENTITY_EDIT_PROBE_IDS)
assert preflight["changed_field"] == "e_t"

assert sum(
    a != b
    for a, b in zip(
        FACTUAL_PROBE_IDS,
        ENTITY_EDIT_PROBE_IDS,
        strict=True,
    )
) == 1

assert FACTUAL_PROBE_IDS[1] != ENTITY_EDIT_PROBE_IDS[1]

# ------------------------------------------------------------
# Archived inputs
# ------------------------------------------------------------

with np.load(OBS_PATH, allow_pickle=False) as data:
    observation = {
        "agentview": data["agentview_image"].copy(),
        "wrist": data["wrist_image"].copy(),
        "position": data["eef_position"].copy(),
        "quaternion": data["eef_quaternion"].copy(),
        "gripper": data["gripper_qpos"].copy(),
        "instruction": str(data["task_instruction"].item()),
    }

assert observation["instruction"] == INSTRUCTION
assert observation["instruction"] == baseline["original_instruction"]
assert observation["instruction"] != FACTUAL_CONDITION.model_task_text()

observation_hashes = {
    key: sha256_array(observation[key])
    for key in ("agentview", "wrist", "position", "quaternion", "gripper")
}

assert observation_hashes == baseline["observation_fingerprints"]
assert sha256_file(OBS_PATH) == baseline["observation_file_sha256"]

noise_array = np.load(NOISE_PATH, allow_pickle=False)

assert noise_array.shape == (1, 50, 32)
assert noise_array.dtype == np.float32
assert np.isfinite(noise_array).all()
assert sha256_array(noise_array) == baseline["noise_array_sha256"]

noise = torch.from_numpy(np.ascontiguousarray(noise_array).copy())
noise_hash_before = tensor_sha256(noise)

# ------------------------------------------------------------
# Freeze and independently reconstruct the probe
# ------------------------------------------------------------

probe = make_fixed_probe_adapter(hidden_size=960)

probe_hash_before = adapter_parameter_sha256(probe)

assert (
    probe_hash_before
    == preflight["adapter_parameter_sha256"]
)

ids_a = torch.tensor(
    [FACTUAL_PROBE_IDS], dtype=torch.long
)

ids_b = torch.tensor(
    [ENTITY_EDIT_PROBE_IDS], dtype=torch.long
)

with torch.no_grad():
    delta_a = probe(ids_a)
    delta_b = probe(ids_b)

assert sha256_array(delta_a.numpy()) == preflight["delta_a_sha256"]
assert sha256_array(delta_b.numpy()) == preflight["delta_b_sha256"]

assert torch.count_nonzero(delta_a).item() > 0
assert not torch.equal(delta_a, delta_b)

zero_adapter = ReasoningStateAdapter(
    vocab_sizes=VOCAB_SIZES,
    hidden_size=960,
    embedding_dim=EMBEDDING_DIM,
).cpu().eval()

with torch.no_grad():
    assert torch.count_nonzero(zero_adapter(ids_a)).item() == 0

probe.requires_grad_(False)
zero_adapter.requires_grad_(False)

print("Archived observation and noise fingerprints: PASS")
print("Frozen probe parameter fingerprint: PASS")
print("Independent adapter-output fingerprints: PASS")
print("Original instruction only:", observation["instruction"])

# ------------------------------------------------------------
# Actual pretrained checkpoint
# ------------------------------------------------------------

weights_path = CHECKPOINT / "model.safetensors"
weights_hash_before = sha256_file(weights_path)

assert weights_hash_before == baseline["checkpoint_weights_sha256"]

config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
)

config.device = "cpu"
config.load_vlm_weights = False
config.vlm_model_name = str(BACKBONE)

assert config.chunk_size == 50
assert config.max_action_dim == 32
assert config.tokenizer_max_length == 48

env_config = LiberoEnv(
    task="libero_spatial",
    observation_height=256,
    observation_width=256,
)

env_preprocessor, _ = make_env_pre_post_processors(
    env_config, config
)

preprocessor, postprocessor = make_pre_post_processors(
    config,
    pretrained_path=str(RUNTIME),
)

print()
print("Loading actual pretrained policy...")

start = time.perf_counter()

policy = SmolVLAPolicy.from_pretrained(
    str(CHECKPOINT),
    config=config,
    local_files_only=True,
    strict=True,
)

policy.eval()

loading_seconds = time.perf_counter() - start

state_proj = policy.model.state_proj

assert state_proj.out_features == 960
assert state_proj.weight.device.type == "cpu"

initial_hook_count = len(state_proj._forward_hooks)
state_proj_hash_before = parameter_sha256(state_proj)

print("Checkpoint loading seconds:", round(loading_seconds, 3))
print("State-projection dimension:", state_proj.out_features)

# ------------------------------------------------------------
# Identical preprocessing for all conditions
# ------------------------------------------------------------

def make_batch():
    raw = {
        "pixels": {
            "image": observation["agentview"].copy(),
            "image2": observation["wrist"].copy(),
        },
        "robot_state": {
            "eef": {
                "pos": observation["position"][None, :].copy(),
                "quat": observation["quaternion"][None, :].copy(),
            },
            "gripper": {
                "qpos": observation["gripper"][None, :].copy(),
            },
        },
    }

    processed = preprocess_observation(raw)

    # Keep task text unchanged across every condition.
    processed["task"] = [observation["instruction"]]

    processed = env_preprocessor(processed)

    return preprocessor(processed)


def run_condition(identifier, adapter=None, reasoning_ids=None):
    batch = make_batch()

    input_hashes = {
        name: tensor_fingerprint(value)
        for name, value in batch.items()
        if isinstance(value, torch.Tensor)
    }

    tokens = (
        batch["observation.language.tokens"]
        .detach()
        .cpu()
        .contiguous()
        .numpy()
    )

    token_hash = sha256_array(tokens)

    assert token_hash == baseline["records"][0]["language_token_sha256"]

    active_tokens = int(
        batch["observation.language.attention_mask"].sum().item()
    )

    assert active_tokens == 20
    assert batch["observation.state"].shape[0] == 1

    policy.reset()

    hook_calls = 0
    start = time.perf_counter()

    def predict():
        with torch.inference_mode():
            with torch.autocast(
                device_type="cpu",
                dtype=torch.bfloat16,
            ):
                return policy.select_action(
                    batch,
                    noise=noise.clone(),
                )

    if adapter is None:
        predicted = predict()
    else:
        assert reasoning_ids is not None

        with inject_reasoning_at_state_projection(
            state_proj,
            adapter,
            reasoning_ids,
        ) as counter:
            predicted = predict()

        hook_calls = counter["count"]

        if hook_calls != 1:
            raise RuntimeError(
                f"{identifier}: expected one hook call; got {hook_calls}"
            )

    elapsed = time.perf_counter() - start

    assert len(state_proj._forward_hooks) == initial_hook_count

    predicted = predicted.float()

    normalized = action_array(
        predicted.detach().cpu().numpy()
    )

    postprocessed = action_array(
        postprocessor(predicted)
        .detach()
        .cpu()
        .float()
        .numpy()
    )

    print()
    print("Condition:", identifier)
    print("Hook calls:", hook_calls)
    print("Normalized action:", normalized.tolist())
    print("Postprocessed action:", postprocessed.tolist())
    print("Inference seconds:", round(elapsed, 3))

    return {
        "condition_id": identifier,
        "adapter_attached": adapter is not None,
        "reasoning_ids": (
            reasoning_ids.tolist()
            if reasoning_ids is not None
            else None
        ),
        "hook_invocations": hook_calls,
        "active_instruction_tokens": active_tokens,
        "language_token_sha256": token_hash,
        "input_fingerprints": input_hashes,
        "normalized_first_action": normalized.tolist(),
        "normalized_action_sha256": sha256_array(normalized),
        "postprocessed_first_action": postprocessed.tolist(),
        "postprocessed_action_sha256": sha256_array(postprocessed),
        "inference_seconds": elapsed,
    }


# ------------------------------------------------------------
# Six prespecified real-checkpoint conditions
# ------------------------------------------------------------

a = run_condition("A_unmodified")

z = run_condition(
    "Z_zero_adapter",
    zero_adapter,
    ids_a,
)

p = run_condition(
    "P_fixed_probe_A",
    probe,
    ids_a,
)

q = run_condition(
    "Q_fixed_probe_B",
    probe,
    ids_b,
)

r = run_condition(
    "R_fixed_probe_A_repeat",
    probe,
    ids_a,
)

c = run_condition("C_restored_unmodified")

records = [a, z, p, q, r, c]

# ------------------------------------------------------------
# Independent comparison dimensions
# ------------------------------------------------------------

reference = baseline["records"][0]

def same_action(record, other, key):
    return bool(np.array_equal(
        action_array(record[key]),
        action_array(other[key]),
    ))


baseline_conditions = (a, z, c)

baseline_identity = all(
    same_action(item, reference, "normalized_first_action")
    and same_action(item, reference, "postprocessed_first_action")
    for item in baseline_conditions
)

probe_repeat_exact = (
    same_action(p, r, "normalized_first_action")
    and same_action(p, r, "postprocessed_first_action")
)

input_fingerprints_equal = all(
    record["input_fingerprints"] == a["input_fingerprints"]
    for record in records
)

token_fingerprints_equal = all(
    record["language_token_sha256"]
    == reference["language_token_sha256"]
    for record in records
)

expected_hook_counts = [0, 1, 1, 1, 1, 0]

hook_counts_correct = (
    [item["hook_invocations"] for item in records]
    == expected_hook_counts
)

noise_unchanged = tensor_sha256(noise) == noise_hash_before
probe_hash_after = adapter_parameter_sha256(probe)

probe_unchanged = probe_hash_before == probe_hash_after

state_proj_hash_after = parameter_sha256(state_proj)

state_proj_unchanged = (
    state_proj_hash_before == state_proj_hash_after
)

checkpoint_unchanged = (
    weights_hash_before == sha256_file(weights_path)
)

hook_restored = (
    len(state_proj._forward_hooks) == initial_hook_count
)

no_gradients = all(
    parameter.grad is None
    for parameter in probe.parameters()
)

checks = {
    "baseline_zero_and_restored_exact_match": baseline_identity,
    "fixed_probe_A_exact_repeat": probe_repeat_exact,
    "all_preprocessed_input_fingerprints_equal": input_fingerprints_equal,
    "all_instruction_token_fingerprints_equal": token_fingerprints_equal,
    "hook_invocations_correct": hook_counts_correct,
    "noise_tensor_unchanged": noise_unchanged,
    "frozen_probe_parameters_unchanged": probe_unchanged,
    "in_memory_state_projection_unchanged": state_proj_unchanged,
    "checkpoint_weight_file_unchanged": checkpoint_unchanged,
    "hook_count_restored": hook_restored,
    "probe_parameter_gradients_absent": no_gradients,
}

normalized_activation_l2 = action_l2(
    p["normalized_first_action"],
    a["normalized_first_action"],
)

normalized_id_change_l2 = action_l2(
    q["normalized_first_action"],
    p["normalized_first_action"],
)

postprocessed_activation_l2 = action_l2(
    p["postprocessed_first_action"],
    a["postprocessed_first_action"],
)

postprocessed_id_change_l2 = action_l2(
    q["postprocessed_first_action"],
    p["postprocessed_first_action"],
)

diagnostics = {
    "normalized_probe_activation_l2": normalized_activation_l2,
    "normalized_reasoning_id_change_l2": normalized_id_change_l2,
    "postprocessed_probe_activation_l2": postprocessed_activation_l2,
    "postprocessed_reasoning_id_change_l2": postprocessed_id_change_l2,
    "probe_activation_sensitivity_observed": normalized_activation_l2 > 0,
    "reasoning_id_sensitivity_observed": normalized_id_change_l2 > 0,
}

report = {
    "schema_version": "day14_real_fixed_probe_v1",
    "date": "2026-09-29",
    "block": 3,
    "experiment": "untrained_real_policy_conditioning_probe",
    "prior_baseline_report": str(BASELINE_PATH),
    "prior_probe_preflight": str(PREFLIGHT_PATH),
    "observation_path": str(OBS_PATH),
    "observation_file_sha256": sha256_file(OBS_PATH),
    "observation_fingerprints": observation_hashes,
    "original_instruction": observation["instruction"],
    "reasoning_compiled_into_task_text": False,
    "noise_path": str(NOISE_PATH),
    "noise_seed": 20260925,
    "noise_array_sha256": sha256_array(noise_array),
    "noise_shape": list(noise_array.shape),
    "checkpoint_path": str(CHECKPOINT),
    "checkpoint_weights_sha256": weights_hash_before,
    "state_projection_sha256_before": state_proj_hash_before,
    "state_projection_sha256_after": state_proj_hash_after,
    "device": "cpu",
    "autocast_dtype": "bfloat16",
    "adapter_parameter_sha256_before": probe_hash_before,
    "adapter_parameter_sha256_after": probe_hash_after,
    "adapter_hidden_size": 960,
    "adapter_is_trained": False,
    "reasoning_ids_a": list(FACTUAL_PROBE_IDS),
    "reasoning_ids_b": list(ENTITY_EDIT_PROBE_IDS),
    "changed_categorical_field": "e_t",
    "semantic_equivalence_independently_validated": False,
    "model_loading_seconds": loading_seconds,
    "records": records,
    "checks": checks,
    "diagnostics": diagnostics,
    "all_experimental_validity_checks_passed": all(checks.values()),
    "model_inferences": 6,
    "adapter_training_steps": 0,
    "simulator_actions": 0,
    "reported_output_scope": "first_action_only",
}

save_json_atomic(DESTINATION, report)

print()
print("=" * 76)
print("EXPERIMENTAL VALIDITY CHECKS")
print("=" * 76)

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print()
print("=" * 76)
print("PRESPECIFIED TECHNICAL SENSITIVITY MEASUREMENTS")
print("=" * 76)

for name, value in diagnostics.items():
    print(f"{name}: {value}")

print()
print("Report:", DESTINATION.relative_to(ROOT))
print("Adapter trained on demonstrations: NO")
print("Simulator actions: 0")

if not report["all_experimental_validity_checks_passed"]:
    raise RuntimeError(
        "EXPERIMENTAL VALIDITY: FAIL. "
        "The report has been retained for investigation."
    )

print("REAL FIXED-PROBE EXPERIMENTAL VALIDITY: PASS")

if diagnostics["probe_activation_sensitivity_observed"]:
    print("NONZERO ADAPTER ACTION SENSITIVITY: OBSERVED")
else:
    print("NONZERO ADAPTER ACTION SENSITIVITY: NOT DETECTED")

if diagnostics["reasoning_id_sensitivity_observed"]:
    print("ONE-FIELD REASONING-ID ACTION SENSITIVITY: OBSERVED")
else:
    print("ONE-FIELD REASONING-ID ACTION SENSITIVITY: NOT DETECTED")

print("REAL FIXED-PROBE EXPERIMENT: COMPLETE")
