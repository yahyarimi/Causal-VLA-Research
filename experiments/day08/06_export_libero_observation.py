"""
Day 8: Export a genuine LIBERO observation.

Purpose:
1. Reproduce LIBERO-Spatial task 0, initial state 0.
2. Allow the simulator to stabilize.
3. Save both raw RGB camera observations.
4. Save the original robot-state measurements.
5. Record the task instruction and reproducibility metadata.

Important:
- No pretrained model is loaded.
- No learned action is executed.
- No camera transformations are applied yet.
"""

import os
import sys
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np


# Configure MuJoCo before importing the simulator.
os.environ.setdefault("MUJOCO_GL", "egl")


HOME = Path.home()

PROJECT = HOME / "msc_thesis/project"

OPENVLA = HOME / "msc_thesis/third_party/openvla"

OUTPUT = PROJECT / "outputs/day08"

OUTPUT.mkdir(parents=True, exist_ok=True)


sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(OPENVLA))


from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_env,
    get_libero_dummy_action,
)


# ==================================================
# Configuration
# ==================================================

SUITE_NAME = "libero_spatial"

TASK_ID = 0

INITIAL_STATE_ID = 0

SEED = 7

WARMUP_STEPS = 10

RESOLUTION = 256


OBSERVATION_PATH = (
    OUTPUT
    / "libero_spatial_task00_state00_raw.npz"
)

REPORT_PATH = (
    OUTPUT
    / "libero_observation_export_report.json"
)


# ==================================================
# Utilities
# ==================================================

def image_hash(image):

    contiguous = np.ascontiguousarray(image)

    return hashlib.sha256(
        contiguous.tobytes()
    ).hexdigest()


def inspect_array(name, value):

    array = np.asarray(value)

    print(
        f"{name}: shape={array.shape}, "
        f"dtype={array.dtype}"
    )

    return array


# ==================================================
# Initialize LIBERO
# ==================================================

print("=" * 75)

print("DAY 8: GENUINE LIBERO OBSERVATION EXPORT")

print("=" * 75)


suite = benchmark.get_benchmark_dict()[
    SUITE_NAME
]()


task = suite.get_task(
    TASK_ID
)


initial_states = suite.get_task_init_states(
    TASK_ID
)


assert INITIAL_STATE_ID < len(
    initial_states
)


env = None


try:

    env, instruction = get_libero_env(
        task,
        model_family="openvla",
        resolution=RESOLUTION,
    )


    env.seed(SEED)

    env.reset()


    obs = env.set_init_state(
        initial_states[INITIAL_STATE_ID]
    )


    # Stabilize the simulator before observation
    # capture. These are environment warmup steps,
    # not learned-model actions.

    dummy_action = get_libero_dummy_action(
        "openvla"
    )


    for _ in range(WARMUP_STEPS):

        obs, _, _, _ = env.step(
            dummy_action
        )


    # ==============================================
    # Extract raw observations
    # ==============================================

    agentview = inspect_array(
        "Agent-view camera",
        obs["agentview_image"],
    )


    wrist = inspect_array(
        "Wrist camera",
        obs["robot0_eye_in_hand_image"],
    )


    eef_pos = inspect_array(
        "End-effector position",
        obs["robot0_eef_pos"],
    )


    eef_quat = inspect_array(
        "End-effector quaternion",
        obs["robot0_eef_quat"],
    )


    gripper = inspect_array(
        "Gripper joint positions",
        obs["robot0_gripper_qpos"],
    )


    # ==============================================
    # Validate observation dimensions
    # ==============================================

    assert agentview.shape == (
        256, 256, 3
    )

    assert wrist.shape == (
        256, 256, 3
    )

    assert agentview.dtype == np.uint8

    assert wrist.dtype == np.uint8

    assert eef_pos.shape == (3,)

    assert eef_quat.shape == (4,)

    assert gripper.shape == (2,)


    for value in [
        eef_pos,
        eef_quat,
        gripper,
    ]:

        assert np.all(
            np.isfinite(value)
        )


    assert isinstance(
        instruction,
        str,
    )

    assert instruction.strip()


    # ==============================================
    # Save observations without transformations
    # ==============================================

    np.savez_compressed(
        OBSERVATION_PATH,

        agentview_image=agentview,

        wrist_image=wrist,

        eef_position=eef_pos,

        eef_quaternion=eef_quat,

        gripper_qpos=gripper,

        task_instruction=np.asarray(
            instruction
        ),
    )


    # ==============================================
    # Reproducibility metadata
    # ==============================================

    report = {

        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "suite":
            SUITE_NAME,

        "task_id":
            TASK_ID,

        "initial_state_id":
            INITIAL_STATE_ID,

        "seed":
            SEED,

        "warmup_steps":
            WARMUP_STEPS,

        "camera_resolution":
            RESOLUTION,

        "task_instruction":
            instruction,

        "agentview_sha256":
            image_hash(agentview),

        "wrist_sha256":
            image_hash(wrist),

        "eef_position":
            eef_pos.tolist(),

        "eef_quaternion":
            eef_quat.tolist(),

        "gripper_qpos":
            gripper.tolist(),

        "camera_rotation_applied":
            False,

        "state_conversion_applied":
            False,

        "learned_model_loaded":
            False,

        "learned_action_executed":
            False,

        "observation_file":
            str(OBSERVATION_PATH),
    }


    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )


    print("\nTask instruction:")

    print(instruction)


    print("\nAgent-view SHA256:")

    print(
        report["agentview_sha256"]
    )


    print("\nWrist-camera SHA256:")

    print(
        report["wrist_sha256"]
    )


    print("\nSaved observation:")

    print(OBSERVATION_PATH)


    print("\nSaved report:")

    print(REPORT_PATH)


    print("\n" + "=" * 75)

    print("OBSERVATION EXPORT PASSED")

    print("=" * 75)


finally:

    if env is not None:

        env.close()
