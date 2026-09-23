"""
Day 8: First genuine pretrained SmolVLA inference.

Uses:
- Real LIBERO observation
- Official LeRobot observation conversion
- Official LIBERO environment processor
- Original SmolVLA normalization statistics
- Pretrained SmolVLA checkpoint

The experiment supports two modes:

1. --preflight-only
   Validate the complete observation-processing pipeline.

2. Default
   Load the pretrained model and produce one CPU prediction.

No action is executed in the simulator.
"""

import argparse
import json
import os
import resource
import time
import traceback

from datetime import datetime, timezone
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

from lerobot.policies.factory import (
    make_pre_post_processors,
)

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)


# ============================================================
# Experiment configuration
# ============================================================

HOME = Path.home()

PROJECT = HOME / "msc_thesis/project"

OUTPUT = PROJECT / "outputs/day08"

CHECKPOINT = (
    HOME / "msc_thesis/checkpoints/smolvla_libero"
)

BACKBONE = (
    HOME / "msc_thesis/checkpoints/smolvlm_backbone_assets"
)

RUNTIME = (
    HOME / "msc_thesis/checkpoints/smolvla_cpu_processors"
)

OBSERVATION = (
    OUTPUT / "libero_spatial_task00_state00_raw.npz"
)

REPORT = (
    OUTPUT / "first_smolvla_inference_report.json"
)

PREFLIGHT_REPORT = (
    OUTPUT / "first_smolvla_preflight_report.json"
)

CHECKPOINT_REVISION = (
    "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
)

LEROBOT_REVISION = (
    "7e241bd630a3719a56157a497ce5d08f244784f1"
)


# ============================================================
# Utilities
# ============================================================

PROCESS = psutil.Process(os.getpid())


def rss_gib():

    return PROCESS.memory_info().rss / 1024**3


def peak_rss_gib():

    return (
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss / 1024**2
    )


def available_ram_gib():

    return psutil.virtual_memory().available / 1024**3


def log(message):

    print(message, flush=True)


def save_report(report, path):

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            report,
            f,
            indent=2,
        )


def tensor_info(value):

    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": str(value.device),
    }


# ============================================================
# Arguments
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--preflight-only",
    action="store_true",
)

args = parser.parse_args()


# ============================================================
# Preliminary validation
# ============================================================

log("=" * 75)

log("DAY 8: FIRST GENUINE SMOLVLA INFERENCE")

log("=" * 75)


required_files = [
    OBSERVATION,
    CHECKPOINT / "config.json",
    CHECKPOINT / "model.safetensors",
    BACKBONE / "config.json",
    BACKBONE / "tokenizer.json",
    RUNTIME / "policy_preprocessor.json",
    RUNTIME / "policy_postprocessor.json",
]


for filename in required_files:

    if not filename.is_file():

        raise FileNotFoundError(filename)


if torch.cuda.is_available():

    raise RuntimeError(
        "CUDA is visible. This experiment must run "
        "with CUDA_VISIBLE_DEVICES disabled."
    )


torch.set_num_threads(4)

torch.manual_seed(7)


report = {
    "timestamp_utc":
        datetime.now(timezone.utc).isoformat(),

    "checkpoint_revision":
        CHECKPOINT_REVISION,

    "lerobot_revision":
        LEROBOT_REVISION,

    "execution_device":
        "cpu",

    "seed":
        7,

    "preflight_only":
        args.preflight_only,

    "model_loaded":
        False,

    "inference_executed":
        False,
}


# ============================================================
# 1. Load the genuine exported observation
# ============================================================

log("\nLoading exported LIBERO observation...")


with np.load(
    OBSERVATION,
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
        data["task_instruction"].item()
    )


assert agentview.shape == (256, 256, 3)

assert wrist.shape == (256, 256, 3)

assert position.shape == (3,)

assert quaternion.shape == (4,)

assert gripper.shape == (2,)


quaternion_norm = float(
    np.linalg.norm(quaternion)
)


assert abs(quaternion_norm - 1.0) < 1e-3


log("Observation loaded successfully.")

log(f"Instruction: {instruction}")

log(
    f"Quaternion norm: {quaternion_norm:.6f}"
)


# ============================================================
# 2. Reconstruct LeRobot's environment-observation format
# ============================================================

# The official vectorized LIBERO evaluation pipeline
# supplies batched robot-state components.
#
# Our saved observation contains a single state,
# so we explicitly add batch dimension B=1.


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


log(
    "\nApplying official LeRobot observation conversion..."
)


observation = preprocess_observation(
    raw_observation
)


observation["task"] = [
    instruction
]


original_agentview = observation[
    "observation.images.image"
].clone()


original_wrist = observation[
    "observation.images.image2"
].clone()


assert original_agentview.shape == (
    1, 3, 256, 256
)

assert original_wrist.shape == (
    1, 3, 256, 256
)


# ============================================================
# 3. Configure the pretrained policy
# ============================================================

config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
)


config.device = "cpu"

config.load_vlm_weights = False

config.vlm_model_name = str(
    BACKBONE
)


# ============================================================
# 4. Apply official LIBERO preprocessing
# ============================================================

env_config = LiberoEnv(
    task="libero_spatial",
    observation_height=256,
    observation_width=256,
)


env_preprocessor, env_postprocessor = (
    make_env_pre_post_processors(
        env_config,
        config,
    )
)


log("\nApplying official LIBERO processor...")


observation = env_preprocessor(
    observation
)


processed_agentview = observation[
    "observation.images.image"
]


processed_wrist = observation[
    "observation.images.image2"
]


# Verify that the official processor rotated
# both images by exactly 180 degrees.


assert torch.equal(
    processed_agentview,
    torch.flip(
        original_agentview,
        dims=[2, 3],
    ),
)


assert torch.equal(
    processed_wrist,
    torch.flip(
        original_wrist,
        dims=[2, 3],
    ),
)


state = observation[
    "observation.state"
]


assert state.shape == (1, 8)


assert torch.all(
    torch.isfinite(state)
)


assert torch.allclose(
    state[0, :3],
    torch.tensor(
        position,
        dtype=torch.float32,
    ),
    atol=1e-6,
)


assert torch.allclose(
    state[0, 6:],
    torch.tensor(
        gripper,
        dtype=torch.float32,
    ),
    atol=1e-6,
)


log("Both camera rotations verified.")

log("Eight-dimensional robot state verified.")

log(
    f"Robot state: {state[0].tolist()}"
)


# ============================================================
# 5. Apply original SmolVLA preprocessing
# ============================================================

log(
    "\nLoading saved SmolVLA preprocessing "
    "and postprocessing..."
)


preprocessor, postprocessor = (
    make_pre_post_processors(
        config,
        pretrained_path=str(RUNTIME),
    )
)


batch = preprocessor(
    observation
)


required_features = [
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
]


for key in required_features:

    assert key in batch

    assert torch.is_tensor(
        batch[key]
    )

    assert batch[key].device.type == "cpu"

    assert torch.all(
        torch.isfinite(
            batch[key]
        )
    )


log("\nPolicy input features:")


for key, value in batch.items():

    if torch.is_tensor(value):

        log(
            f"{key}: {tensor_info(value)}"
        )

    else:

        log(
            f"{key}: {type(value).__name__}"
        )


assert batch[
    "observation.images.image"
].shape[0] == 1


assert batch[
    "observation.images.image2"
].shape[0] == 1


assert batch[
    "observation.state"
].shape == (1, 8)


report.update(
    {
        "observation_validation":
            True,

        "camera_rotation_verified":
            True,

        "state_shape_verified":
            True,

        "policy_preprocessing_passed":
            True,

        "raw_state":
            state[0].tolist(),

        "input_features": {
            key: tensor_info(batch[key])
            for key in required_features
        },
    }
)


log(
    "\nCOMPLETE OBSERVATION PREFLIGHT: PASS"
)


# ============================================================
# Stop before model loading if requested
# ============================================================

if args.preflight_only:

    save_report(
        report,
        PREFLIGHT_REPORT,
    )

    log(
        "\nPreflight report saved."
    )

    log(
        "No model loaded. No inference performed."
    )

    raise SystemExit(0)


# ============================================================
# 6. Controlled pretrained-model loading
# ============================================================

try:

    initial_ram = available_ram_gib()

    report[
        "available_ram_before_loading_gib"
    ] = round(initial_ram, 4)


    if initial_ram < 7.0:

        raise RuntimeError(
            "Insufficient available RAM for "
            "the planned CPU inference test."
        )


    log(
        "\nLoading complete pretrained SmolVLA..."
    )


    start_load = time.perf_counter()


    model = SmolVLAPolicy.from_pretrained(
        str(CHECKPOINT),

        config=config,

        local_files_only=True,

        strict=True,
    )


    model.eval()

    model.reset()


    loading_time = (
        time.perf_counter() - start_load
    )


    report["model_loaded"] = True

    report[
        "model_loading_seconds"
    ] = round(loading_time, 3)


    log(
        f"Model loaded in {loading_time:.2f} seconds."
    )


    log(
        f"Process RAM after loading: "
        f"{rss_gib():.3f} GiB"
    )


    # ========================================================
    # 7. First genuine learned prediction
    # ========================================================

    log(
        "\nRunning the first genuine "
        "SmolVLA CPU prediction..."
    )


    start_inference = time.perf_counter()


    with torch.inference_mode():

        with torch.autocast(
            device_type="cpu",
            dtype=torch.bfloat16,
        ):

            normalized_action = (
                model.select_action(batch)
            )


    inference_time = (
        time.perf_counter() - start_inference
    )


    normalized_action = (
        normalized_action.float()
    )


    # Restore the checkpoint's original
    # action normalization.


    action = postprocessor(
        normalized_action
    )


    action = action.detach().cpu().float()


    action_numpy = (
        action.numpy().reshape(-1)
    )


    assert action_numpy.shape == (7,)


    assert np.all(
        np.isfinite(action_numpy)
    )


    report.update(
        {
            "inference_executed":
                True,

            "inference_seconds":
                round(
                    inference_time,
                    3,
                ),

            "normalized_action":
                normalized_action.detach()
                .cpu()
                .reshape(-1)
                .tolist(),

            "predicted_action":
                action_numpy.tolist(),

            "process_rss_gib":
                round(rss_gib(), 4),

            "peak_process_rss_gib":
                round(peak_rss_gib(), 4),

            "remaining_available_ram_gib":
                round(
                    available_ram_gib(),
                    4,
                ),
        }
    )


    log(
        "\nGENUINE LEARNED ACTION:"
    )

    log(
        str(
            action_numpy.tolist()
        )
    )


    log(
        f"\nInference duration: "
        f"{inference_time:.2f} seconds"
    )


    log(
        f"Peak process RAM: "
        f"{peak_rss_gib():.3f} GiB"
    )


    log(
        "\nFIRST GENUINE SMOLVLA "
        "INFERENCE: PASS"
    )


except Exception as exc:

    report["error"] = {
        "type":
            type(exc).__name__,

        "message":
            str(exc),
    }

    log(
        "\nInference experiment failed:"
    )

    traceback.print_exc()

    raise


finally:

    report[
        "final_peak_process_rss_gib"
    ] = round(
        peak_rss_gib(),
        4,
    )

    save_report(
        report,
        REPORT,
    )

    log(
        f"\nReport saved: {REPORT}"
    )
