"""
September 29 — Block 1.

Reproducible original-instruction baseline using the actual
pretrained SmolVLA checkpoint.

This experiment:
- uses archived LIBERO-Spatial task-0 state-0;
- uses the archived seed-20260925 noise tensor;
- uses the original instruction, without compiled reasoning;
- performs two independently reset CPU predictions;
- records the normalized and postprocessed FIRST action;
- does not train, attach an adapter, or execute simulator actions.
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
    ROOT
    / "outputs/day10/multistate_observations/task_00_state_00.npz"
)
NOISE_PATH = ROOT / "outputs/day12/noise_seed_20260925.npy"
ARCHIVE_PATH = (
    ROOT / "outputs/day12/multiseed_seed20260925_state00.json"
)

OUT = ROOT / "outputs/day14"
DESTINATION = OUT / "01_real_checkpoint_baseline.json"

from src.reasoning.libero_task0_conditions import (
    FACTUAL_CONDITION,
    INSTRUCTION,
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
    hasher = hashlib.sha256()

    with path.open("rb") as stream:
        while True:
            block = stream.read(4 * 1024 * 1024)

            if not block:
                break

            hasher.update(block)

    return hasher.hexdigest()


def sha256_array(value):
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes()).hexdigest()


def save_json_atomic(path, report):
    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


print("=" * 74)
print("SEPTEMBER 29 — REAL SMOLVLA BASELINE")
print("=" * 74)

if DESTINATION.exists():
    raise FileExistsError(
        f"Existing baseline report will not be overwritten: {DESTINATION}"
    )

for path in (
    OBS_PATH,
    NOISE_PATH,
    ARCHIVE_PATH,
    CHECKPOINT / "config.json",
    CHECKPOINT / "model.safetensors",
):
    if not path.is_file():
        raise FileNotFoundError(path)

if not BACKBONE.is_dir() or not RUNTIME.is_dir():
    raise FileNotFoundError(
        "Missing archived VLM assets or CPU processor directory."
    )

torch.set_num_threads(4)

archive = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))

assert archive["noise_seed"] == 20260925
assert archive["state_id"] == 0
assert archive["noise_shape"] == [1, 50, 32]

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

# Explicitly ensure today's task text is not the previously
# compiled factual reasoning prompt.
assert observation["instruction"] != FACTUAL_CONDITION.model_task_text()

fingerprints = {
    key: sha256_array(observation[key])
    for key in ("agentview", "wrist", "position", "quaternion", "gripper")
}

assert fingerprints == archive["observation_fingerprints"]

noise_array = np.load(NOISE_PATH, allow_pickle=False)

assert noise_array.shape == (1, 50, 32)
assert noise_array.dtype == np.float32
assert np.isfinite(noise_array).all()

noise_hash = sha256_array(noise_array)

assert noise_hash == archive["noise_sha256"], (
    "The archived noise array differs from the historical source."
)

noise_file_hash = sha256_file(NOISE_PATH)
noise = torch.from_numpy(np.ascontiguousarray(noise_array).copy())

print("Observation fingerprint verification: PASS")
print("Archived noise-array fingerprint verification: PASS")
print("Noise-array SHA-256:", noise_hash)
print("Original instruction:", observation["instruction"])
print("Compiled reasoning appended: NO")
print("Execution device: CPU")

weights_path = CHECKPOINT / "model.safetensors"
weights_hash_before = sha256_file(weights_path)

print()
print("Loading pretrained checkpoint...")

config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
)

config.device = "cpu"
config.load_vlm_weights = False
config.vlm_model_name = str(BACKBONE)

assert config.chunk_size == 50
assert config.max_action_dim == 32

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

loading_start = time.perf_counter()

model = SmolVLAPolicy.from_pretrained(
    str(CHECKPOINT),
    config=config,
    local_files_only=True,
    strict=True,
)

model.eval()

loading_seconds = time.perf_counter() - loading_start

print("Checkpoint loading seconds:", round(loading_seconds, 3))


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

    # The language input is intentionally ONLY the original instruction.
    processed["task"] = [observation["instruction"]]

    processed = env_preprocessor(processed)

    return preprocessor(processed)


def run_once(run_id):
    # Build the batch independently on every run.
    batch = make_batch()

    tokens = (
        batch["observation.language.tokens"]
        .detach()
        .cpu()
        .contiguous()
        .numpy()
    )

    attention_mask = batch["observation.language.attention_mask"]

    token_hash = sha256_array(tokens)
    active_tokens = int(attention_mask.sum().item())

    if not 0 < active_tokens <= config.tokenizer_max_length:
        raise RuntimeError("Invalid or truncated original instruction.")

    prepared_state = batch["observation.state"]

    assert prepared_state.shape[0] == 1
    assert prepared_state.device.type == "cpu"
    assert tuple(noise.shape) == (
        prepared_state.shape[0],
        config.chunk_size,
        config.max_action_dim,
    )

    model.reset()

    start = time.perf_counter()

    with torch.inference_mode():
        with torch.autocast(
            device_type="cpu",
            dtype=torch.bfloat16,
        ):
            normalized = model.select_action(
                batch,
                noise=noise.clone(),
            )

    elapsed = time.perf_counter() - start

    normalized = normalized.float()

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

    if normalized_array.shape != (7,):
        raise RuntimeError("Unexpected normalized first-action shape.")

    if postprocessed_array.shape != (7,):
        raise RuntimeError("Unexpected postprocessed first-action shape.")

    if not (
        np.isfinite(normalized_array).all()
        and np.isfinite(postprocessed_array).all()
    ):
        raise RuntimeError("Non-finite predicted action.")

    print()
    print(f"Run {run_id}:")
    print("Active instruction tokens:", active_tokens)
    print("Language-token SHA-256:", token_hash)
    print("Normalized first action:", normalized_array.tolist())
    print("Postprocessed first action:", postprocessed_array.tolist())
    print("Inference seconds:", round(elapsed, 3))

    return {
        "run_id": run_id,
        "active_instruction_tokens": active_tokens,
        "language_token_sha256": token_hash,
        "normalized_first_action": normalized_array.tolist(),
        "normalized_action_sha256": sha256_array(normalized_array),
        "postprocessed_first_action": postprocessed_array.tolist(),
        "postprocessed_action_sha256": sha256_array(postprocessed_array),
        "inference_seconds": elapsed,
    }


first = run_once(1)
second = run_once(2)

first_norm = np.asarray(
    first["normalized_first_action"], dtype=np.float32
)
second_norm = np.asarray(
    second["normalized_first_action"], dtype=np.float32
)

first_post = np.asarray(
    first["postprocessed_first_action"], dtype=np.float32
)
second_post = np.asarray(
    second["postprocessed_first_action"], dtype=np.float32
)

normalized_exact = bool(np.array_equal(first_norm, second_norm))
postprocessed_exact = bool(np.array_equal(first_post, second_post))

token_hashes_match = (
    first["language_token_sha256"]
    == second["language_token_sha256"]
)

weights_hash_after = sha256_file(weights_path)
checkpoint_unchanged = weights_hash_before == weights_hash_after

report = {
    "schema_version": "day14_original_instruction_baseline_v1",
    "date": "2026-09-29",
    "block": 1,
    "experiment": "real_pretrained_original_instruction_baseline",
    "observation_path": str(OBS_PATH),
    "observation_file_sha256": sha256_file(OBS_PATH),
    "observation_fingerprints": fingerprints,
    "original_instruction": observation["instruction"],
    "instruction_sha256": hashlib.sha256(
        observation["instruction"].encode("utf-8")
    ).hexdigest(),
    "reasoning_compiled_into_task_text": False,
    "reasoning_adapter_attached": False,
    "checkpoint_path": str(CHECKPOINT),
    "checkpoint_weights_sha256": weights_hash_before,
    "checkpoint_weights_unchanged": checkpoint_unchanged,
    "noise_path": str(NOISE_PATH),
    "noise_file_sha256": noise_file_hash,
    "noise_array_sha256": noise_hash,
    "noise_shape": list(noise_array.shape),
    "noise_seed": 20260925,
    "device": "cpu",
    "autocast_dtype": "bfloat16",
    "torch_version": torch.__version__,
    "inference_api": "SmolVLAPolicy.select_action",
    "reported_output_scope": "first_action_only",
    "checkpoint_loading_seconds": loading_seconds,
    "records": [first, second],
    "token_hashes_match": token_hashes_match,
    "normalized_first_action_exact_repeat": normalized_exact,
    "postprocessed_first_action_exact_repeat": postprocessed_exact,
    "normalized_first_action_repeat_l2": float(
        np.linalg.norm(first_norm.astype(np.float64)
                       - second_norm.astype(np.float64))
    ),
    "postprocessed_first_action_repeat_l2": float(
        np.linalg.norm(first_post.astype(np.float64)
                       - second_post.astype(np.float64))
    ),
    "model_inferences": 2,
    "adapter_training_steps": 0,
    "simulator_actions": 0,
    "comparison_to_old_compiled_prompt_performed": False,
}

save_json_atomic(DESTINATION, report)

print()
print("=" * 74)
print("REPRODUCIBILITY RESULTS")
print("=" * 74)

print("Instruction-token fingerprints equal:", token_hashes_match)
print("Normalized first actions exactly equal:", normalized_exact)
print("Postprocessed first actions exactly equal:", postprocessed_exact)
print("Checkpoint weights unchanged:", checkpoint_unchanged)
print("Report:", DESTINATION.relative_to(ROOT))

if not all((
    token_hashes_match,
    normalized_exact,
    postprocessed_exact,
    checkpoint_unchanged,
)):
    raise RuntimeError(
        "BASELINE REPRODUCIBILITY: FAIL. "
        "Both predictions have been retained for investigation."
    )

print("REAL-CHECKPOINT BASELINE: PASS")
