"""
Day 9: First short closed-loop SmolVLA rollout in LIBERO.

Architecture:

causal_vla:
    LIBERO simulator

        observation
            |
            v

smolvla_local subprocess:
    persistent pretrained SmolVLA

        learned action
            |
            v

causal_vla:
    bound action to actual env.action_spec
    execute action
    obtain next observation
    repeat

The model is loaded once for the entire rollout.
"""

import argparse
import csv
import hashlib
import json
import os
import select
import subprocess
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np


os.environ.setdefault(
    "MUJOCO_GL",
    "egl",
)


# ============================================================
# Paths
# ============================================================

HOME = Path.home()

PROJECT = HOME / "msc_thesis/project"

OPENVLA = (
    HOME / "msc_thesis/third_party/openvla"
)

SMOLVLA_PYTHON = (
    HOME
    / "miniconda3/envs/"
      "smolvla_local/bin/python"
)

SERVER_SCRIPT = (
    PROJECT
    / "experiments/day09/"
      "04_smolvla_cpu_server.py"
)

OUTPUT = PROJECT / "outputs/day09"

ROLLOUT_DIR = (
    OUTPUT / "short_closed_loop"
)

ROLLOUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


REPORT_PATH = (
    OUTPUT
    / "short_closed_loop_rollout.json"
)

CSV_PATH = (
    OUTPUT
    / "short_closed_loop_rollout.csv"
)

DAY8_OBSERVATION = (
    PROJECT
    / "outputs/day08/"
      "libero_observation_export_report.json"
)


# ============================================================
# LIBERO imports
# ============================================================

sys.path.insert(
    0,
    str(PROJECT),
)

sys.path.insert(
    0,
    str(OPENVLA),
)


from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_env,
    get_libero_dummy_action,
)


# ============================================================
# Arguments
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--steps",
    type=int,
    default=5,
)

args = parser.parse_args()


if not 1 <= args.steps <= 20:

    raise ValueError(
        "--steps must be between 1 and 20 "
        "for this short-rollout experiment."
    )


# ============================================================
# Utilities
# ============================================================

def image_hash(image):

    image = np.ascontiguousarray(
        image
    )

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def vector(value):

    value = np.asarray(
        value,
        dtype=np.float64,
    )

    assert np.all(
        np.isfinite(value)
    )

    return value


def save_observation(
    path,
    obs,
    instruction,
):

    np.savez_compressed(
        path,

        agentview_image=
            np.asarray(
                obs[
                    "agentview_image"
                ]
            ),

        wrist_image=
            np.asarray(
                obs[
                    "robot0_eye_in_hand_image"
                ]
            ),

        eef_position=
            np.asarray(
                obs[
                    "robot0_eef_pos"
                ]
            ),

        eef_quaternion=
            np.asarray(
                obs[
                    "robot0_eef_quat"
                ]
            ),

        gripper_qpos=
            np.asarray(
                obs[
                    "robot0_gripper_qpos"
                ]
            ),

        task_instruction=
            np.asarray(
                instruction
            ),
    )


def send_command(
    process,
    command,
):

    process.stdin.write(
        json.dumps(command)
        + "\n"
    )

    process.stdin.flush()


def read_marker(
    process,
    target_marker,
    timeout_seconds=120,
):

    deadline = (
        time.monotonic()
        + timeout_seconds
    )


    while True:

        remaining = (
            deadline
            - time.monotonic()
        )


        if remaining <= 0:

            raise TimeoutError(
                f"Timed out waiting for "
                f"{target_marker}"
            )


        ready, _, _ = select.select(
            [process.stdout],
            [],
            [],
            remaining,
        )


        if not ready:

            raise TimeoutError(
                f"Timed out waiting for "
                f"{target_marker}"
            )


        line = process.stdout.readline()


        if line == "":

            raise RuntimeError(
                "SmolVLA server terminated "
                f"with code {process.poll()}."
            )


        line = line.rstrip()


        print(
            "[SmolVLA]",
            line,
            flush=True,
        )


        if "\t" not in line:

            continue


        marker, payload = (
            line.split(
                "\t",
                1,
            )
        )


        payload = json.loads(
            payload
        )


        if marker == "BRIDGE_ERROR":

            raise RuntimeError(
                json.dumps(
                    payload,
                    indent=2,
                )
            )


        if marker == target_marker:

            return payload


# ============================================================
# Experiment
# ============================================================

print("=" * 78)

print(
    "DAY 9: FIRST SHORT CLOSED-LOOP "
    "SMOLVLA ROLLOUT"
)

print("=" * 78)

print(
    "\nRequested learned-control steps:",
    args.steps,
)


with open(
    DAY8_OBSERVATION,
    encoding="utf-8",
) as f:

    day8_observation = json.load(f)


suite = benchmark.get_benchmark_dict()[
    "libero_spatial"
]()

task = suite.get_task(0)

initial_states = (
    suite.get_task_init_states(0)
)


env, instruction = get_libero_env(
    task,
    model_family="openvla",
    resolution=256,
)


server = None

records = []


try:

    # ========================================================
    # Reconstruct benchmark state
    # ========================================================

    env.seed(7)

    env.reset()

    obs = env.set_init_state(
        initial_states[0]
    )


    dummy = get_libero_dummy_action(
        "openvla"
    )


    for _ in range(10):

        obs, _, _, _ = env.step(
            dummy
        )


    initial_eef = vector(
        obs["robot0_eef_pos"]
    )


    # ========================================================
    # Reproducibility check
    # ========================================================

    initial_agent_hash = image_hash(
        obs["agentview_image"]
    )

    initial_wrist_hash = image_hash(
        obs[
            "robot0_eye_in_hand_image"
        ]
    )


    agent_match = (
        initial_agent_hash
        == day8_observation[
            "agentview_sha256"
        ]
    )


    wrist_match = (
        initial_wrist_hash
        == day8_observation[
            "wrist_sha256"
        ]
    )


    print(
        "\nInitial agent-view hash match:",
        agent_match,
    )

    print(
        "Initial wrist hash match:",
        wrist_match,
    )


    if not (
        agent_match
        and wrist_match
    ):

        raise RuntimeError(
            "Initial observation does not "
            "match Day-8 inference state."
        )


    # ========================================================
    # Real simulator bounds
    # ========================================================

    low, high = env.env.action_spec


    low = np.asarray(
        low,
        dtype=np.float64,
    )

    high = np.asarray(
        high,
        dtype=np.float64,
    )


    assert low.shape == (7,)
    assert high.shape == (7,)


    print(
        "\nSimulator action bounds:"
    )

    print(
        "low =",
        low.tolist(),
    )

    print(
        "high =",
        high.tolist(),
    )


    # ========================================================
    # Start persistent SmolVLA server
    # ========================================================

    print(
        "\nLaunching persistent "
        "SmolVLA policy..."
    )


    process_env = os.environ.copy()


    for key in [
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ]:

        process_env.pop(
            key,
            None,
        )


    process_env[
        "CUDA_VISIBLE_DEVICES"
    ] = ""

    process_env[
        "HF_HUB_OFFLINE"
    ] = "1"

    process_env[
        "TRANSFORMERS_OFFLINE"
    ] = "1"

    process_env[
        "TOKENIZERS_PARALLELISM"
    ] = "false"

    process_env[
        "OMP_NUM_THREADS"
    ] = "4"

    process_env[
        "MKL_NUM_THREADS"
    ] = "4"

    process_env[
        "PYTHONNOUSERSITE"
    ] = "1"


    server = subprocess.Popen(
        [
            str(SMOLVLA_PYTHON),
            "-u",
            str(SERVER_SCRIPT),
        ],

        stdin=subprocess.PIPE,

        stdout=subprocess.PIPE,

        stderr=subprocess.STDOUT,

        text=True,

        bufsize=1,

        env=process_env,
    )


    ready = read_marker(
        server,
        "BRIDGE_READY",
        120,
    )


    print(
        "\nModel loaded once."
    )

    print(
        "Loading time:",
        ready[
            "model_loading_seconds"
        ],
        "seconds",
    )


    # Explicitly clear any policy action queue.

    send_command(
        server,
        {
            "cmd": "reset"
        },
    )


    read_marker(
        server,
        "BRIDGE_RESET",
        30,
    )


    # ========================================================
    # CLOSED-LOOP CONTROL
    # ========================================================

    rollout_start = (
        time.perf_counter()
    )


    task_success = False


    for step_index in range(
        args.steps
    ):

        print(
            "\n" + "=" * 60
        )

        print(
            f"LEARNED STEP "
            f"{step_index + 1}/{args.steps}"
        )

        print(
            "=" * 60
        )


        # ----------------------------------------------------
        # Record current state
        # ----------------------------------------------------

        eef_before = vector(
            obs["robot0_eef_pos"]
        )

        gripper_before = vector(
            obs["robot0_gripper_qpos"]
        )


        agent_hash = image_hash(
            obs["agentview_image"]
        )

        wrist_hash = image_hash(
            obs[
                "robot0_eye_in_hand_image"
            ]
        )


        observation_path = (
            ROLLOUT_DIR
            / f"step_{step_index:03d}_observation.npz"
        )


        save_observation(
            observation_path,
            obs,
            instruction,
        )


        # ----------------------------------------------------
        # Request learned action
        # ----------------------------------------------------

        send_command(
            server,
            {
                "cmd":
                    "predict",

                "request_id":
                    f"rollout-{step_index:03d}",

                "observation_path":
                    str(observation_path),
            },
        )


        prediction = read_marker(
            server,
            "BRIDGE_RESULT",
            120,
        )


        raw_action = np.asarray(
            prediction[
                "raw_model_action"
            ],
            dtype=np.float64,
        )


        assert raw_action.shape == (7,)

        assert np.all(
            np.isfinite(
                raw_action
            )
        )


        # ----------------------------------------------------
        # Bound only to actual simulator contract
        # ----------------------------------------------------

        executed_action = np.clip(
            raw_action,
            low,
            high,
        )


        clipping_delta = (
            executed_action
            - raw_action
        )


        clipped_indices = np.flatnonzero(
            clipping_delta != 0
        ).tolist()


        print(
            "Raw action:",
            raw_action.tolist(),
        )

        print(
            "Executed action:",
            executed_action.tolist(),
        )

        print(
            "Clipped indices:",
            clipped_indices,
        )

        print(
            "Inference seconds:",
            prediction[
                "inference_seconds"
            ],
        )


        # ----------------------------------------------------
        # Execute exactly one action
        # ----------------------------------------------------

        next_obs, reward, done, info = (
            env.step(
                executed_action
            )
        )


        eef_after = vector(
            next_obs[
                "robot0_eef_pos"
            ]
        )


        gripper_after = vector(
            next_obs[
                "robot0_gripper_qpos"
            ]
        )


        eef_delta = (
            eef_after
            - eef_before
        )


        eef_step_l2 = float(
            np.linalg.norm(
                eef_delta
            )
        )


        print(
            "EEF step displacement:",
            eef_step_l2,
            "m",
        )

        print(
            "Reward:",
            float(reward),
        )

        print(
            "Task success:",
            bool(done),
        )


        record = {
            "step":
                step_index,

            "agentview_sha256":
                agent_hash,

            "wrist_sha256":
                wrist_hash,

            "raw_model_action":
                raw_action.tolist(),

            "executed_environment_action":
                executed_action.tolist(),

            "clipped_indices":
                clipped_indices,

            "clipping_delta":
                clipping_delta.tolist(),

            "inference_seconds":
                float(
                    prediction[
                        "inference_seconds"
                    ]
                ),

            "policy_process_rss_gib":
                float(
                    prediction[
                        "process_rss_gib"
                    ]
                ),

            "eef_before":
                eef_before.tolist(),

            "eef_after":
                eef_after.tolist(),

            "eef_delta":
                eef_delta.tolist(),

            "eef_step_l2":
                eef_step_l2,

            "gripper_before":
                gripper_before.tolist(),

            "gripper_after":
                gripper_after.tolist(),

            "reward":
                float(reward),

            "task_success":
                bool(done),

            "observation_file":
                str(observation_path),
        }


        records.append(
            record
        )


        obs = next_obs


        if done:

            task_success = True

            print(
                "\nTask succeeded. "
                "Stopping rollout early."
            )

            break


    total_rollout_seconds = (
        time.perf_counter()
        - rollout_start
    )


    # ========================================================
    # Aggregate measurements
    # ========================================================

    final_eef = vector(
        obs["robot0_eef_pos"]
    )


    net_eef_delta = (
        final_eef
        - initial_eef
    )


    net_eef_displacement = float(
        np.linalg.norm(
            net_eef_delta
        )
    )


    trajectory_path_length = float(
        sum(
            record[
                "eef_step_l2"
            ]
            for record in records
        )
    )


    inference_times = np.asarray(
        [
            record[
                "inference_seconds"
            ]
            for record in records
        ],
        dtype=np.float64,
    )


    total_clipped_components = int(
        sum(
            len(
                record[
                    "clipped_indices"
                ]
            )
            for record in records
        )
    )


    # ========================================================
    # Save JSON
    # ========================================================

    report = {
        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "task_suite":
            "libero_spatial",

        "task_id":
            0,

        "init_state_id":
            0,

        "seed":
            7,

        "warmup_steps":
            10,

        "instruction":
            instruction,

        "requested_learned_steps":
            args.steps,

        "executed_learned_steps":
            len(records),

        "initial_observation_exact_match":
            bool(
                agent_match
                and wrist_match
            ),

        "model_loaded_once":
            True,

        "model_loading_seconds":
            float(
                ready[
                    "model_loading_seconds"
                ]
            ),

        "mean_inference_seconds":
            float(
                inference_times.mean()
            ),

        "std_inference_seconds":
            float(
                inference_times.std(
                    ddof=0
                )
            ),

        "min_inference_seconds":
            float(
                inference_times.min()
            ),

        "max_inference_seconds":
            float(
                inference_times.max()
            ),

        "total_rollout_seconds":
            total_rollout_seconds,

        "initial_eef":
            initial_eef.tolist(),

        "final_eef":
            final_eef.tolist(),

        "net_eef_delta":
            net_eef_delta.tolist(),

        "net_eef_displacement":
            net_eef_displacement,

        "trajectory_path_length":
            trajectory_path_length,

        "total_clipped_components":
            total_clipped_components,

        "task_success":
            task_success,

        "records":
            records,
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


    # ========================================================
    # Save compact CSV
    # ========================================================

    fieldnames = [
        "step",
        "inference_seconds",
        "policy_process_rss_gib",
        "eef_step_l2",
        "reward",
        "task_success",
        "clipped_indices",
    ]


    for i in range(7):

        fieldnames.append(
            f"raw_action_{i}"
        )


    for i in range(7):

        fieldnames.append(
            f"executed_action_{i}"
        )


    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()


        for record in records:

            row = {
                "step":
                    record["step"],

                "inference_seconds":
                    record[
                        "inference_seconds"
                    ],

                "policy_process_rss_gib":
                    record[
                        "policy_process_rss_gib"
                    ],

                "eef_step_l2":
                    record[
                        "eef_step_l2"
                    ],

                "reward":
                    record["reward"],

                "task_success":
                    record[
                        "task_success"
                    ],

                "clipped_indices":
                    json.dumps(
                        record[
                            "clipped_indices"
                        ]
                    ),
            }


            for i, value in enumerate(
                record[
                    "raw_model_action"
                ]
            ):

                row[
                    f"raw_action_{i}"
                ] = value


            for i, value in enumerate(
                record[
                    "executed_environment_action"
                ]
            ):

                row[
                    f"executed_action_{i}"
                ] = value


            writer.writerow(
                row
            )


    # ========================================================
    # Print final summary
    # ========================================================

    print(
        "\n" + "=" * 78
    )

    print(
        "SHORT CLOSED-LOOP "
        "ROLLOUT SUMMARY"
    )

    print("=" * 78)


    print(
        "Learned steps executed:",
        len(records),
    )


    print(
        "Mean inference time:",
        float(
            inference_times.mean()
        ),
        "seconds",
    )


    print(
        "Inference std:",
        float(
            inference_times.std(
                ddof=0
            )
        ),
        "seconds",
    )


    print(
        "Net EEF displacement:",
        net_eef_displacement,
        "m",
    )


    print(
        "EEF trajectory path length:",
        trajectory_path_length,
        "m",
    )


    print(
        "Total clipped action components:",
        total_clipped_components,
    )


    print(
        "Task success:",
        task_success,
    )


    print(
        "\nJSON report:",
        REPORT_PATH,
    )


    print(
        "CSV report:",
        CSV_PATH,
    )


    print(
        "\nFIRST CLOSED-LOOP "
        "SMOLVLA ROLLOUT: PASS"
    )


finally:

    # ========================================================
    # Graceful server shutdown
    # ========================================================

    if server is not None:

        try:

            if server.poll() is None:

                send_command(
                    server,
                    {
                        "cmd":
                            "shutdown"
                    },
                )

                try:

                    read_marker(
                        server,
                        "BRIDGE_SHUTDOWN",
                        10,
                    )

                except Exception:
                    pass


            server.wait(
                timeout=10
            )


        except Exception:

            server.kill()


    env.close()
