"""
September 29 — Block 2.

Real pretrained SmolVLA zero-adapter integration test.

Three independently reset predictions:
A: unmodified policy
B: policy with zero-initialized reasoning adapter
C: restored unmodified policy

No adapter training, nonzero intervention, or simulator actions.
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

DESTINATION = ROOT / "outputs/day14/03_zero_adapter_real_integration.json"

from src.reasoning.libero_task0_conditions import (
    FACTUAL_CONDITION,
    INSTRUCTION,
)
from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
    inject_reasoning_at_state_projection,
)

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import (
    make_env_pre_post_processors,
    preprocess_observation,
)
from lerobot.envs.configs import LiberoEnv
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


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


def tensor_fingerprint(tensor):
    value = tensor.detach().cpu().contiguous()

    if value.ndim == 0:
        value = value.reshape(1)

    raw = value.view(torch.uint8).numpy().tobytes()

    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def save_json_atomic(path, report):
    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


print("=" * 76)
print("SEPTEMBER 29 — BLOCK 2 REAL-CHECKPOINT ZERO-ADAPTER TEST")
print("=" * 76)

if DESTINATION.exists():
    raise FileExistsError(
        f"Existing integration report will not be overwritten: {DESTINATION}"
    )

torch.set_num_threads(4)

baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

assert (
    baseline["schema_version"]
    == "day14_original_instruction_baseline_v1"
)

assert baseline["normalized_first_action_exact_repeat"] is True
assert baseline["postprocessed_first_action_exact_repeat"] is True
assert baseline["reasoning_adapter_attached"] is False
assert baseline["model_inferences"] == 2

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

assert observation["instruction"] != (
    FACTUAL_CONDITION.model_task_text()
)

observation_fingerprints = {
    key: sha256_array(observation[key])
    for key in ("agentview", "wrist", "position", "quaternion", "gripper")
}

assert (
    observation_fingerprints
    == baseline["observation_fingerprints"]
)

noise_array = np.load(NOISE_PATH, allow_pickle=False)

assert noise_array.shape == (1, 50, 32)
assert noise_array.dtype == np.float32
assert np.isfinite(noise_array).all()
assert sha256_array(noise_array) == baseline["noise_array_sha256"]

noise = torch.from_numpy(
    np.ascontiguousarray(noise_array).copy()
)

weights_path = CHECKPOINT / "model.safetensors"
weights_hash_before = sha256_file(weights_path)

assert (
    weights_hash_before
    == baseline["checkpoint_weights_sha256"]
)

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
    env_config,
    config,
)

preprocessor, postprocessor = make_pre_post_processors(
    config,
    pretrained_path=str(RUNTIME),
)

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

state_projection = policy.model.state_proj

assert state_projection.weight.device.type == "cpu"

hidden_size = state_projection.out_features

print("Checkpoint loaded.")
print("State-projection hidden dimension:", hidden_size)
print("Loading seconds:", round(loading_seconds, 3))

# Temporary categorical IDs. These do not yet constitute
# a finalized training-data ontology.
vocab_sizes = (2, 3, 2, 3, 2)

reasoning_ids = torch.tensor(
    [[0, 0, 0, 0, 0]],
    dtype=torch.long,
    device="cpu",
)

adapter = ReasoningStateAdapter(
    vocab_sizes=vocab_sizes,
    hidden_size=hidden_size,
    embedding_dim=16,
)

adapter.eval()

with torch.no_grad():
    initial_delta = adapter(reasoning_ids)

assert initial_delta.shape == (1, hidden_size)
assert torch.count_nonzero(initial_delta).item() == 0

print("Zero-initialized adapter output: verified")


def projection_fingerprint():
    digest = hashlib.sha256()

    for name, parameter in state_projection.named_parameters():
        digest.update(name.encode("utf-8"))

        array = (
            parameter.detach()
            .cpu()
            .contiguous()
            .numpy()
        )

        digest.update(np.ascontiguousarray(array).tobytes())

    return digest.hexdigest()


projection_hash_before = projection_fingerprint()
original_hook_count = len(state_projection._forward_hooks)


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

    # Reasoning input is intentionally separate from this text.
    processed["task"] = [observation["instruction"]]

    processed = env_preprocessor(processed)

    return preprocessor(processed)


def predict_first_action(batch):
    with torch.inference_mode():
        with torch.autocast(
            device_type="cpu",
            dtype=torch.bfloat16,
        ):
            prediction = policy.select_action(
                batch,
                noise=noise.clone(),
            )

    return prediction.float()


def run_condition(condition_id, use_adapter):
    batch = make_batch()

    input_fingerprints = {
        key: tensor_fingerprint(value)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }

    token_array = (
        batch["observation.language.tokens"]
        .detach()
        .cpu()
        .contiguous()
        .numpy()
    )

    active_tokens = int(
        batch[
            "observation.language.attention_mask"
        ].sum().item()
    )

    assert active_tokens == 20

    token_hash = sha256_array(token_array)

    assert (
        token_hash
        == baseline["records"][0]["language_token_sha256"]
    )

    prepared_state = batch["observation.state"]

    assert prepared_state.shape[0] == 1
    assert prepared_state.device.type == "cpu"

    policy.reset()

    start = time.perf_counter()
    hook_calls = 0

    if use_adapter:
        with inject_reasoning_at_state_projection(
            state_projection,
            adapter,
            reasoning_ids,
        ) as counter:
            normalized = predict_first_action(batch)

        hook_calls = counter["count"]

        if hook_calls != 1:
            raise RuntimeError(
                f"Expected one state-projection hook call, got {hook_calls}"
            )

    else:
        normalized = predict_first_action(batch)

    elapsed = time.perf_counter() - start

    # The integration must leave no registered hook behind.
    assert len(state_projection._forward_hooks) == original_hook_count

    normalized_array = (
        normalized.detach()
        .cpu()
        .contiguous()
        .numpy()
        .astype(np.float32)
        .reshape(-1)
    )

    postprocessed_array = (
        postprocessor(normalized)
        .detach()
        .cpu()
        .float()
        .numpy()
        .astype(np.float32)
        .reshape(-1)
    )

    assert normalized_array.shape == (7,)
    assert postprocessed_array.shape == (7,)

    assert np.isfinite(normalized_array).all()
    assert np.isfinite(postprocessed_array).all()

    print()
    print("Condition:", condition_id)
    print("Hook calls:", hook_calls)
    print("Normalized first action:", normalized_array.tolist())
    print("Postprocessed first action:", postprocessed_array.tolist())
    print("Inference seconds:", round(elapsed, 3))

    return {
        "condition_id": condition_id,
        "adapter_attached_during_inference": use_adapter,
        "hook_invocations": hook_calls,
        "active_instruction_tokens": active_tokens,
        "language_token_sha256": token_hash,
        "input_fingerprints": input_fingerprints,
        "normalized_first_action": normalized_array.tolist(),
        "normalized_action_sha256": sha256_array(normalized_array),
        "postprocessed_first_action": postprocessed_array.tolist(),
        "postprocessed_action_sha256": sha256_array(
            postprocessed_array
        ),
        "inference_seconds": elapsed,
    }


# A: Actual pretrained policy, without the adapter.
a = run_condition("A_unmodified", False)

# B: Same policy and same inputs, temporarily conditioned
# by an adapter whose output is identically zero.
b = run_condition("B_zero_initialized_adapter", True)

# C: Original policy again, after the hook has been removed.
c = run_condition("C_restored_unmodified", False)


def action(record, key):
    return np.asarray(record[key], dtype=np.float32)


reference = baseline["records"][0]

normalized_equal = all(
    np.array_equal(
        action(record, "normalized_first_action"),
        action(reference, "normalized_first_action"),
    )
    for record in (a, b, c)
)

postprocessed_equal = all(
    np.array_equal(
        action(record, "postprocessed_first_action"),
        action(reference, "postprocessed_first_action"),
    )
    for record in (a, b, c)
)

inputs_equal = (
    a["input_fingerprints"]
    == b["input_fingerprints"]
    == c["input_fingerprints"]
)

tokens_equal = (
    a["language_token_sha256"]
    == b["language_token_sha256"]
    == c["language_token_sha256"]
)

weights_hash_after = sha256_file(weights_path)
projection_hash_after = projection_fingerprint()

weights_unchanged = weights_hash_before == weights_hash_after
projection_unchanged = projection_hash_before == projection_hash_after
hooks_restored = (
    len(state_projection._forward_hooks) == original_hook_count
)

checks = {
    "normalized_actions_exactly_match_archived_baseline": normalized_equal,
    "postprocessed_actions_exactly_match_archived_baseline": postprocessed_equal,
    "all_preprocessed_tensor_fingerprints_equal": inputs_equal,
    "all_language_token_fingerprints_equal": tokens_equal,
    "zero_adapter_hook_invoked_exactly_once": b["hook_invocations"] == 1,
    "unmodified_runs_have_no_adapter_hook_calls": (
        a["hook_invocations"] == 0 and c["hook_invocations"] == 0
    ),
    "hook_count_restored": hooks_restored,
    "checkpoint_weight_file_unchanged": weights_unchanged,
    "in_memory_state_projection_unchanged": projection_unchanged,
}

report = {
    "schema_version": "day14_real_zero_adapter_integration_v1",
    "date": "2026-09-29",
    "block": 2,
    "experiment": "real_pretrained_zero_adapter_identity",
    "prior_baseline_report": str(BASELINE_PATH),
    "observation_path": str(OBS_PATH),
    "observation_file_sha256": sha256_file(OBS_PATH),
    "observation_fingerprints": observation_fingerprints,
    "original_instruction": observation["instruction"],
    "reasoning_compiled_into_task_text": False,
    "noise_path": str(NOISE_PATH),
    "noise_seed": 20260925,
    "noise_array_sha256": sha256_array(noise_array),
    "noise_shape": list(noise_array.shape),
    "checkpoint_path": str(CHECKPOINT),
    "checkpoint_weights_sha256": weights_hash_before,
    "state_projection_sha256_before": projection_hash_before,
    "state_projection_sha256_after": projection_hash_after,
    "device": "cpu",
    "autocast_dtype": "bfloat16",
    "torch_version": str(torch.__version__),
    "adapter_hidden_size": hidden_size,
    "adapter_embedding_dim": 16,
    "adapter_vocabulary_sizes": list(vocab_sizes),
    "reasoning_ids": reasoning_ids.tolist(),
    "zero_adapter_output_verified": True,
    "model_loading_seconds": loading_seconds,
    "records": [a, b, c],
    "checks": checks,
    "model_inferences": 3,
    "adapter_training_steps": 0,
    "simulator_actions": 0,
    "reported_output_scope": "first_action_only",
    "all_checks_passed": all(checks.values()),
}

save_json_atomic(DESTINATION, report)

print()
print("=" * 76)
print("REAL-CHECKPOINT INTEGRATION ACCEPTANCE CHECKS")
print("=" * 76)

for key, passed in checks.items():
    print(f"{key}: {'PASS' if passed else 'FAIL'}")

print("Report:", DESTINATION.relative_to(ROOT))

if not report["all_checks_passed"]:
    raise RuntimeError(
        "ZERO-ADAPTER INTEGRATION: FAIL. "
        "The saved report is retained for investigation."
    )

print("REAL-CHECKPOINT ZERO-ADAPTER INTEGRATION: PASS")
