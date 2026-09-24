"""
Day 9: Persistent SmolVLA bridge preflight.

Runs inside causal_vla.

Objectives:
1. Reconstruct the Day-8 LIBERO observation.
2. Launch the SmolVLA server using smolvla_local Python.
3. Keep the model loaded persistently.
4. Send one real LIBERO observation.
5. Receive one learned action.
6. Compare it with the Day-8 inference result.
7. Verify simulator bounds.

No learned action is executed.
"""

import hashlib
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


os.environ.setdefault(
    "MUJOCO_GL",
    "egl",
)


HOME = Path.home()

PROJECT = HOME / "msc_thesis/project"

OPENVLA = (
    HOME
    / "msc_thesis/third_party/openvla"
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

OUTPUT = (
    PROJECT / "outputs/day09"
)

BRIDGE_DIR = (
    OUTPUT / "bridge"
)

BRIDGE_DIR.mkdir(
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


from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_env,
    get_libero_dummy_action,
)


DAY8_INFERENCE = (
    PROJECT
    / "outputs/day08/"
      "first_smolvla_inference_report.json"
)

DAY8_OBSERVATION = (
    PROJECT
    / "outputs/day08/"
      "libero_observation_export_report.json"
)

REPORT_PATH = (
    OUTPUT
    / "policy_bridge_preflight.json"
)


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def sha256_image(image):

    image = np.ascontiguousarray(
        image
    )

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def read_marker(
    process,
    target_marker,
    timeout_seconds,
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

            code = process.poll()

            raise RuntimeError(
                "SmolVLA server terminated "
                f"unexpectedly with code {code}."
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


        if marker == "BRIDGE_ERROR":

            error = json.loads(
                payload
            )

            raise RuntimeError(
                json.dumps(
                    error,
                    indent=2,
                )
            )


        if marker == target_marker:

            return json.loads(
                payload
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


# ------------------------------------------------------------
# Load previous evidence
# ------------------------------------------------------------

print("=" * 78)
print("DAY 9: PERSISTENT SMOLVLA BRIDGE PREFLIGHT")
print("=" * 78)


with open(
    DAY8_INFERENCE,
    encoding="utf-8",
) as f:

    day8_inference = json.load(f)


with open(
    DAY8_OBSERVATION,
    encoding="utf-8",
) as f:

    day8_observation = json.load(f)


reference_action = np.asarray(
    day8_inference[
        "predicted_action"
    ],
    dtype=np.float64,
)


# ------------------------------------------------------------
# Reconstruct real LIBERO observation
# ------------------------------------------------------------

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


try:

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


    agentview = np.asarray(
        obs["agentview_image"]
    )

    wrist = np.asarray(
        obs[
            "robot0_eye_in_hand_image"
        ]
    )


    agent_hash = sha256_image(
        agentview
    )

    wrist_hash = sha256_image(
        wrist
    )


    print(
        "\nAgent-view hash match:",
        agent_hash
        == day8_observation[
            "agentview_sha256"
        ],
    )

    print(
        "Wrist hash match:",
        wrist_hash
        == day8_observation[
            "wrist_sha256"
        ],
    )


    assert (
        agent_hash
        == day8_observation[
            "agentview_sha256"
        ]
    )

    assert (
        wrist_hash
        == day8_observation[
            "wrist_sha256"
        ]
    )


    request_path = (
        BRIDGE_DIR
        / "preflight_observation.npz"
    )


    np.savez(
        request_path,

        agentview_image=
            agentview,

        wrist_image=
            wrist,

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


    # --------------------------------------------------------
    # Launch persistent inference server
    # --------------------------------------------------------

    print(
        "\nLaunching persistent "
        "SmolVLA CPU server..."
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
        "\nBridge ready:"
    )

    print(
        json.dumps(
            ready,
            indent=2,
        )
    )


    # --------------------------------------------------------
    # First bridge prediction
    # --------------------------------------------------------

    send_command(
        server,
        {
            "cmd":
                "predict",

            "request_id":
                "preflight-000",

            "observation_path":
                str(request_path),
        },
    )


    result = read_marker(
        server,
        "BRIDGE_RESULT",
        120,
    )


    action = np.asarray(
        result[
            "raw_model_action"
        ],
        dtype=np.float64,
    )


    assert action.shape == (7,)

    assert np.all(
        np.isfinite(action)
    )


    print(
        "\nBridge learned action:"
    )

    print(
        action.tolist()
    )


    difference = (
        action
        - reference_action
    )


    max_abs_difference = float(
        np.max(
            np.abs(
                difference
            )
        )
    )


    same_as_day8 = bool(
        np.allclose(
            action,
            reference_action,
            atol=1e-6,
            rtol=0.0,
        )
    )


    print(
        "\nMatches Day-8 prediction "
        "within 1e-6:",
        same_as_day8,
    )


    print(
        "Maximum absolute difference:",
        max_abs_difference,
    )


    # --------------------------------------------------------
    # Verify environment-compatible action
    # --------------------------------------------------------

    low, high = env.env.action_spec

    low = np.asarray(
        low,
        dtype=np.float64,
    )

    high = np.asarray(
        high,
        dtype=np.float64,
    )


    executed_candidate = np.clip(
        action,
        low,
        high,
    )


    print(
        "\nEnvironment-valid candidate:"
    )

    print(
        executed_candidate.tolist()
    )


    report = {
        "agentview_hash_match":
            True,

        "wrist_hash_match":
            True,

        "server_ready":
            True,

        "server_model_loading_seconds":
            ready[
                "model_loading_seconds"
            ],

        "server_process_rss_gib":
            ready[
                "process_rss_gib"
            ],

        "bridge_inference_seconds":
            result[
                "inference_seconds"
            ],

        "bridge_process_rss_gib":
            result[
                "process_rss_gib"
            ],

        "day8_reference_action":
            reference_action.tolist(),

        "bridge_raw_model_action":
            action.tolist(),

        "action_difference":
            difference.tolist(),

        "max_abs_difference":
            max_abs_difference,

        "same_as_day8_atol_1e6":
            same_as_day8,

        "action_low":
            low.tolist(),

        "action_high":
            high.tolist(),

        "environment_valid_candidate":
            executed_candidate.tolist(),

        "learned_action_executed":
            False,

        "closed_loop_rollout":
            False,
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
        "\nReport saved:"
    )

    print(REPORT_PATH)


    print("\n" + "=" * 78)

    print("POLICY BRIDGE PREFLIGHT: PASS")

    print(
        "Persistent model loaded once."
    )

    print(
        "No learned action executed."
    )

    print("=" * 78)


finally:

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
