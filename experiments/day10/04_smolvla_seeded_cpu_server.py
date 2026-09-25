"""
September 25 Catch-Up — Block 2

Persistent CPU SmolVLA inference server with explicit
flow-matching noise control.

Runs inside the smolvla_local environment.

Protocol
--------
stdin: one JSON command per line

predict:
{
    "command": "predict",
    "observation_path": "...npz",
    "noise_seed": 20260924
}

shutdown:
{
    "command": "shutdown"
}

Responses are emitted with the marker:
@@SMOLVLA_JSON@@
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import (
    make_env_pre_post_processors,
    preprocess_observation,
)
from lerobot.envs.configs import LiberoEnv
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)


# ============================================================
# Configuration
# ============================================================

HOME = Path.home()

CHECKPOINT = (
    HOME
    / "msc_thesis/checkpoints/smolvla_libero"
)

BACKBONE = (
    HOME
    / "msc_thesis/checkpoints/smolvlm_backbone_assets"
)

RUNTIME = (
    HOME
    / "msc_thesis/checkpoints/smolvla_cpu_processors"
)

MARKER = "@@SMOLVLA_JSON@@"

torch.set_num_threads(4)


def emit(payload):
    print(
        MARKER + json.dumps(payload),
        flush=True,
    )


# ============================================================
# Model configuration
# ============================================================

config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
)

config.device = "cpu"
config.load_vlm_weights = False
config.vlm_model_name = str(BACKBONE)


env_config = LiberoEnv(
    task="libero_spatial",
    observation_height=256,
    observation_width=256,
)


env_preprocessor, _ = (
    make_env_pre_post_processors(
        env_config,
        config,
    )
)


preprocessor, postprocessor = (
    make_pre_post_processors(
        config,
        pretrained_path=str(RUNTIME),
    )
)


# ============================================================
# Load model once
# ============================================================

load_start = time.perf_counter()

model = SmolVLAPolicy.from_pretrained(
    str(CHECKPOINT),
    config=config,
    local_files_only=True,
    strict=True,
)

model.eval()

load_seconds = (
    time.perf_counter()
    - load_start
)


emit(
    {
        "status": "ready",
        "model_loading_seconds": load_seconds,
        "chunk_size": int(config.chunk_size),
        "n_action_steps": int(
            config.n_action_steps
        ),
        "max_action_dim": int(
            config.max_action_dim
        ),
        "num_steps": int(config.num_steps),
        "device": "cpu",
    }
)


# ============================================================
# Observation loading
# ============================================================

def load_batch(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        agentview = (
            data[
                "agentview_image"
            ].copy()
        )

        wrist = (
            data[
                "wrist_image"
            ].copy()
        )

        position = (
            data[
                "eef_position"
            ].copy()
        )

        quaternion = (
            data[
                "eef_quaternion"
            ].copy()
        )

        gripper = (
            data[
                "gripper_qpos"
            ].copy()
        )

        instruction = str(
            data[
                "task_instruction"
            ].item()
        )


    raw = {
        "pixels": {
            "image": agentview,
            "image2": wrist,
        },

        "robot_state": {
            "eef": {
                "pos":
                    position[None, :],

                "quat":
                    quaternion[None, :],
            },

            "gripper": {
                "qpos":
                    gripper[None, :],
            },
        },
    }


    observation = (
        preprocess_observation(raw)
    )

    observation["task"] = [
        instruction
    ]

    observation = (
        env_preprocessor(
            observation
        )
    )

    batch = preprocessor(
        observation
    )

    return batch


# ============================================================
# Seeded inference
# ============================================================

def predict(
    observation_path,
    noise_seed,
):

    batch = load_batch(
        observation_path
    )


    state_tensor = (
        batch[
            "observation.state"
        ]
    )


    noise_shape = (
        state_tensor.shape[0],
        config.chunk_size,
        config.max_action_dim,
    )


    # Reset RNG before sampling noise.
    # Same seed + same shape therefore produces
    # the same explicit flow-matching noise tensor.
    torch.manual_seed(
        int(noise_seed)
    )


    noise = (
        model.model.sample_noise(
            noise_shape,
            state_tensor.device,
        )
    )


    noise_cpu = (
        noise
        .detach()
        .cpu()
        .float()
        .contiguous()
        .numpy()
    )


    noise_sha256 = hashlib.sha256(
        noise_cpu.tobytes()
    ).hexdigest()


    # SmolVLA is not recurrent here.
    # Reset clears any action queue state.
    model.reset()


    start = time.perf_counter()


    with torch.inference_mode():

        with torch.autocast(
            device_type="cpu",
            dtype=torch.bfloat16,
        ):

            normalized = (
                model.select_action(
                    batch,
                    noise=noise.clone(),
                )
            )


    inference_seconds = (
        time.perf_counter()
        - start
    )


    normalized = (
        normalized.float()
    )


    action = postprocessor(
        normalized
    )


    action = (
        action
        .detach()
        .cpu()
        .float()
        .numpy()
        .reshape(-1)
    )


    normalized_array = (
        normalized
        .detach()
        .cpu()
        .float()
        .numpy()
        .reshape(-1)
    )


    if action.shape != (7,):
        raise RuntimeError(
            f"Unexpected action shape: "
            f"{action.shape}"
        )


    if not np.all(
        np.isfinite(action)
    ):
        raise RuntimeError(
            "Non-finite action generated."
        )


    return {
        "status": "ok",

        "noise_seed":
            int(noise_seed),

        "noise_shape":
            list(noise_shape),

        "noise_sha256":
            noise_sha256,

        "noise_mean":
            float(
                noise_cpu.mean()
            ),

        "noise_std":
            float(
                noise_cpu.std()
            ),

        "normalized_action":
            normalized_array.tolist(),

        "raw_model_action":
            action.tolist(),

        "inference_seconds":
            inference_seconds,
    }


# ============================================================
# Command loop
# ============================================================

for raw_line in sys.stdin:

    raw_line = raw_line.strip()

    if not raw_line:
        continue


    try:

        command = json.loads(
            raw_line
        )

        command_name = (
            command.get(
                "command"
            )
        )


        if command_name == "shutdown":

            emit(
                {
                    "status":
                        "shutdown"
                }
            )

            break


        elif command_name == "predict":

            result = predict(
                command[
                    "observation_path"
                ],
                command[
                    "noise_seed"
                ],
            )

            emit(result)


        else:

            emit(
                {
                    "status":
                        "error",

                    "error":
                        (
                            "Unknown command: "
                            f"{command_name}"
                        ),
                }
            )


    except Exception as exc:

        emit(
            {
                "status": "error",
                "error":
                    repr(exc),
            }
        )
