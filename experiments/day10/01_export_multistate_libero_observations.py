"""
September 25 Catch-Up — Block 1
Multi-state LIBERO observation export.

Purpose
-------
Export five independent initial states from the same
LIBERO-Spatial task for controlled learned-VLA evaluation.

No learned model is loaded.
No learned action is executed.
"""

import hashlib
import json
import os
import sys

from datetime import datetime, timezone
from pathlib import Path

import numpy as np


os.environ.setdefault("MUJOCO_GL", "egl")


# ============================================================
# Paths
# ============================================================

HOME = Path.home()

PROJECT = HOME / "msc_thesis/project"

OPENVLA = (
    HOME / "msc_thesis/third_party/openvla"
)

OUTPUT = (
    PROJECT
    / "outputs/day10/multistate_observations"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


sys.path.insert(
    0,
    str(PROJECT),
)

sys.path.insert(
    0,
    str(OPENVLA),
)


# ============================================================
# LIBERO imports
# ============================================================

from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_env,
    get_libero_dummy_action,
)


# ============================================================
# Configuration
# ============================================================

SUITE_NAME = "libero_spatial"

TASK_ID = 0

STATE_IDS = [
    0,
    1,
    2,
    3,
    4,
]

SEED = 7

WARMUP_STEPS = 10

RESOLUTION = 256


REPORT_PATH = (
    PROJECT
    / "outputs/day10/"
      "multistate_observation_export.json"
)


# ============================================================
# Helpers
# ============================================================

def sha256_array(array):

    array = np.ascontiguousarray(
        array
    )

    return hashlib.sha256(
        array.tobytes()
    ).hexdigest()


def finite_vector(value):

    value = np.asarray(
        value,
        dtype=np.float64,
    )

    if not np.all(
        np.isfinite(value)
    ):
        raise RuntimeError(
            "Non-finite robot state encountered."
        )

    return value


# ============================================================
# Experiment
# ============================================================

print("=" * 78)

print(
    "SEPTEMBER 25 — BLOCK 1"
)

print(
    "MULTI-STATE LIBERO OBSERVATION EXPORT"
)

print("=" * 78)


suite = benchmark.get_benchmark_dict()[
    SUITE_NAME
]()


task = suite.get_task(
    TASK_ID
)


initial_states = (
    suite.get_task_init_states(
        TASK_ID
    )
)


print(
    "\nAvailable initial states:",
    len(initial_states),
)


records = []


for state_id in STATE_IDS:

    print(
        "\n" + "=" * 60
    )

    print(
        f"EXPORTING STATE {state_id}"
    )

    print(
        "=" * 60
    )


    env, instruction = get_libero_env(
        task,
        model_family="openvla",
        resolution=RESOLUTION,
    )


    try:

        # Independent deterministic reconstruction
        # for every state.

        env.seed(
            SEED
        )

        env.reset()


        obs = env.set_init_state(
            initial_states[
                state_id
            ]
        )


        dummy_action = np.asarray(
            get_libero_dummy_action(
                "openvla"
            ),
            dtype=np.float64,
        )


        for _ in range(
            WARMUP_STEPS
        ):

            obs, _, _, _ = env.step(
                dummy_action
            )


        # ----------------------------------------------------
        # Extract observation
        # ----------------------------------------------------

        agentview = np.asarray(
            obs[
                "agentview_image"
            ]
        )


        wrist = np.asarray(
            obs[
                "robot0_eye_in_hand_image"
            ]
        )


        eef_position = finite_vector(
            obs[
                "robot0_eef_pos"
            ]
        )


        eef_quaternion = finite_vector(
            obs[
                "robot0_eef_quat"
            ]
        )


        gripper_qpos = finite_vector(
            obs[
                "robot0_gripper_qpos"
            ]
        )


        if agentview.shape != (
            256,
            256,
            3,
        ):
            raise RuntimeError(
                f"Unexpected agent-view shape: "
                f"{agentview.shape}"
            )


        if wrist.shape != (
            256,
            256,
            3,
        ):
            raise RuntimeError(
                f"Unexpected wrist shape: "
                f"{wrist.shape}"
            )


        if eef_position.shape != (3,):
            raise RuntimeError(
                "Unexpected EEF position shape."
            )


        if eef_quaternion.shape != (4,):
            raise RuntimeError(
                "Unexpected quaternion shape."
            )


        if gripper_qpos.shape != (2,):
            raise RuntimeError(
                "Unexpected gripper shape."
            )


        quaternion_norm = float(
            np.linalg.norm(
                eef_quaternion
            )
        )


        agent_hash = sha256_array(
            agentview
        )


        wrist_hash = sha256_array(
            wrist
        )


        # ----------------------------------------------------
        # Save raw observation
        # ----------------------------------------------------

        observation_path = (
            OUTPUT
            / (
                f"task_{TASK_ID:02d}_"
                f"state_{state_id:02d}.npz"
            )
        )


        np.savez_compressed(
            observation_path,

            agentview_image=
                agentview,

            wrist_image=
                wrist,

            eef_position=
                eef_position,

            eef_quaternion=
                eef_quaternion,

            gripper_qpos=
                gripper_qpos,

            task_instruction=
                np.asarray(
                    instruction
                ),

            task_id=
                np.asarray(
                    TASK_ID
                ),

            state_id=
                np.asarray(
                    state_id
                ),

            seed=
                np.asarray(
                    SEED
                ),

            warmup_steps=
                np.asarray(
                    WARMUP_STEPS
                ),
        )


        print(
            "Instruction:",
            instruction,
        )


        print(
            "EEF position:",
            eef_position.tolist(),
        )


        print(
            "Quaternion norm:",
            quaternion_norm,
        )


        print(
            "Agent-view SHA256:",
            agent_hash,
        )


        print(
            "Wrist SHA256:",
            wrist_hash,
        )


        print(
            "Saved:",
            observation_path,
        )


        records.append(
            {
                "state_id":
                    state_id,

                "observation_file":
                    str(
                        observation_path
                    ),

                "instruction":
                    instruction,

                "agentview_shape":
                    list(
                        agentview.shape
                    ),

                "wrist_shape":
                    list(
                        wrist.shape
                    ),

                "agentview_sha256":
                    agent_hash,

                "wrist_sha256":
                    wrist_hash,

                "eef_position":
                    eef_position.tolist(),

                "eef_quaternion":
                    eef_quaternion.tolist(),

                "quaternion_norm":
                    quaternion_norm,

                "gripper_qpos":
                    gripper_qpos.tolist(),
            }
        )


    finally:

        env.close()


# ============================================================
# Cross-state checks
# ============================================================

agent_hashes = [
    record[
        "agentview_sha256"
    ]
    for record in records
]


wrist_hashes = [
    record[
        "wrist_sha256"
    ]
    for record in records
]


unique_agentviews = len(
    set(
        agent_hashes
    )
)


unique_wrist_views = len(
    set(
        wrist_hashes
    )
)


print(
    "\n" + "=" * 78
)

print(
    "MULTI-STATE EXPORT SUMMARY"
)

print("=" * 78)


print(
    "States exported:",
    len(records),
)


print(
    "Unique agent-view images:",
    unique_agentviews,
)


print(
    "Unique wrist images:",
    unique_wrist_views,
)


if len(records) != len(
    STATE_IDS
):

    raise RuntimeError(
        "Not all requested states were exported."
    )


if unique_agentviews < 2:

    raise RuntimeError(
        "Agent-view observations do not vary "
        "across initial states."
    )


# ============================================================
# Save manifest
# ============================================================

report = {
    "timestamp_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "calendar_date":
        "2026-09-25",

    "catch_up_execution_date":
        "2026-09-26",

    "block":
        1,

    "suite":
        SUITE_NAME,

    "task_id":
        TASK_ID,

    "state_ids":
        STATE_IDS,

    "seed":
        SEED,

    "warmup_steps":
        WARMUP_STEPS,

    "resolution":
        RESOLUTION,

    "num_states":
        len(records),

    "unique_agentview_images":
        unique_agentviews,

    "unique_wrist_images":
        unique_wrist_views,

    "records":
        records,

    "learned_model_loaded":
        False,

    "learned_actions_executed":
        0,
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


print(
    "\nManifest saved:"
)

print(
    REPORT_PATH
)


print(
    "\nMULTI-STATE OBSERVATION EXPORT: PASS"
)
