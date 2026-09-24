"""
Day 9: Persistent CPU SmolVLA inference server.

Runs under the smolvla_local Python environment.

Protocol:
- Model loads exactly once.
- JSON commands arrive through stdin.
- Tagged JSON responses are written to stdout.

Commands:
    {"cmd": "predict", "observation_path": "..."}
    {"cmd": "reset"}
    {"cmd": "shutdown"}

No LIBERO simulator is instantiated here.
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import psutil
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


HOME = Path.home()

CHECKPOINT = (
    HOME / "msc_thesis/checkpoints/smolvla_libero"
)

BACKBONE = (
    HOME / "msc_thesis/checkpoints/smolvlm_backbone_assets"
)

RUNTIME = (
    HOME / "msc_thesis/checkpoints/smolvla_cpu_processors"
)

PROCESS = psutil.Process(os.getpid())


def emit(marker, payload):
    print(
        marker + "\t" + json.dumps(payload),
        flush=True,
    )


def rss_gib():
    return PROCESS.memory_info().rss / 1024**3


# ------------------------------------------------------------
# Deterministic experimental setup
# ------------------------------------------------------------

torch.set_num_threads(4)
torch.manual_seed(7)
np.random.seed(7)


# ------------------------------------------------------------
# Load configuration
# ------------------------------------------------------------

config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
)

config.device = "cpu"
config.load_vlm_weights = False
config.vlm_model_name = str(BACKBONE)


# ------------------------------------------------------------
# Load environment processors
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Load policy processors
# ------------------------------------------------------------

preprocessor, postprocessor = (
    make_pre_post_processors(
        config,
        pretrained_path=str(RUNTIME),
    )
)


# ------------------------------------------------------------
# Load model once
# ------------------------------------------------------------

start = time.perf_counter()

model = SmolVLAPolicy.from_pretrained(
    str(CHECKPOINT),
    config=config,
    local_files_only=True,
    strict=True,
)

model.eval()
model.reset()

load_seconds = time.perf_counter() - start


emit(
    "BRIDGE_READY",
    {
        "device": "cpu",
        "model_loading_seconds": load_seconds,
        "process_rss_gib": rss_gib(),
        "pid": os.getpid(),
    },
)


# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------

def predict(observation_path):

    observation_path = Path(
        observation_path
    )

    if not observation_path.is_file():
        raise FileNotFoundError(
            observation_path
        )

    with np.load(
        observation_path,
        allow_pickle=False,
    ) as data:

        agentview = data[
            "agentview_image"
        ].copy()

        wrist = data[
            "wrist_image"
        ].copy()

        position = data[
            "eef_position"
        ].copy()

        quaternion = data[
            "eef_quaternion"
        ].copy()

        gripper = data[
            "gripper_qpos"
        ].copy()

        instruction = str(
            data[
                "task_instruction"
            ].item()
        )


    assert agentview.shape == (
        256, 256, 3
    )

    assert wrist.shape == (
        256, 256, 3
    )

    assert position.shape == (3,)
    assert quaternion.shape == (4,)
    assert gripper.shape == (2,)

    assert np.all(
        np.isfinite(position)
    )

    assert np.all(
        np.isfinite(quaternion)
    )

    assert np.all(
        np.isfinite(gripper)
    )


    raw_observation = {
        "pixels": {
            "image":
                agentview,

            "image2":
                wrist,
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


    observation = preprocess_observation(
        raw_observation
    )

    observation["task"] = [
        instruction
    ]


    observation = env_preprocessor(
        observation
    )

    batch = preprocessor(
        observation
    )


    start = time.perf_counter()


    with torch.inference_mode():

        with torch.autocast(
            device_type="cpu",
            dtype=torch.bfloat16,
        ):

            normalized_action = (
                model.select_action(
                    batch
                )
            )


    inference_seconds = (
        time.perf_counter()
        - start
    )


    normalized_action = (
        normalized_action
        .float()
    )


    action = postprocessor(
        normalized_action
    )


    action = (
        action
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
            "Non-finite model action."
        )


    return {
        "raw_model_action":
            action.tolist(),

        "normalized_action":
            normalized_action
            .detach()
            .cpu()
            .reshape(-1)
            .tolist(),

        "inference_seconds":
            inference_seconds,

        "process_rss_gib":
            rss_gib(),
    }


# ------------------------------------------------------------
# Request loop
# ------------------------------------------------------------

for line in sys.stdin:

    line = line.strip()

    if not line:
        continue

    try:

        request = json.loads(line)

        command = request.get(
            "cmd"
        )


        if command == "predict":

            result = predict(
                request[
                    "observation_path"
                ]
            )

            result[
                "request_id"
            ] = request.get(
                "request_id"
            )

            emit(
                "BRIDGE_RESULT",
                result,
            )


        elif command == "reset":

            model.reset()

            emit(
                "BRIDGE_RESET",
                {
                    "ok": True,
                },
            )


        elif command == "shutdown":

            emit(
                "BRIDGE_SHUTDOWN",
                {
                    "ok": True,
                },
            )

            break


        else:

            raise ValueError(
                f"Unknown command: "
                f"{command}"
            )


    except Exception as exc:

        emit(
            "BRIDGE_ERROR",
            {
                "type":
                    type(exc).__name__,

                "message":
                    str(exc),

                "traceback":
                    traceback.format_exc(),
            },
        )
