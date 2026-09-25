"""
September 25 Catch-Up — Block 2

Multi-state seeded closed-loop SmolVLA evaluation.

Five LIBERO-Spatial initial states are evaluated for
up to five learned actions each.

At corresponding control steps, every state uses the
same explicit SmolVLA flow-matching noise seed.

This is a learned closed-loop baseline experiment.
It is NOT a causal reasoning-faithfulness experiment.
"""

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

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

PROJECT = (
    HOME / "msc_thesis/project"
)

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
    / "experiments/day10/"
      "04_smolvla_seeded_cpu_server.py"
)

OUTPUT = (
    PROJECT
    / "outputs/day10"
)

REPORT_PATH = (
    OUTPUT
    / "multistate_seeded_closed_loop.json"
)

CSV_PATH = (
    OUTPUT
    / "multistate_seeded_closed_loop.csv"
)

BASELINE_MANIFEST = (
    OUTPUT
    / "multistate_observation_export.json"
)

MARKER = "@@SMOLVLA_JSON@@"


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
    get_libero_dummy_action,
    get_libero_env,
)


# ============================================================
# Experiment configuration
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

MAX_LEARNED_STEPS = 5

RESOLUTION = 256


# Same per-step noise schedule for every state.
NOISE_SEEDS = [
    20260924,
    20260925,
    20260926,
    20260927,
    20260928,
]


if len(NOISE_SEEDS) != MAX_LEARNED_STEPS:
    raise RuntimeError(
        "Noise schedule length mismatch."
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


def nested_success(env):

    candidate = getattr(
        env,
        "env",
        None,
    )

    if (
        candidate is not None
        and hasattr(
            candidate,
            "_check_success",
        )
    ):
        return bool(
            candidate._check_success()
        )

    return False


# ============================================================
# Load previous multi-state export manifest
# ============================================================

with open(
    BASELINE_MANIFEST,
    "r",
    encoding="utf-8",
) as f:

    baseline_manifest = (
        json.load(f)
    )


baseline_by_state = {
    int(record["state_id"]):
        record
    for record
    in baseline_manifest[
        "records"
    ]
}


# ============================================================
# Start persistent SmolVLA server
# ============================================================

server_env = os.environ.copy()

for key in [
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
]:
    server_env.pop(
        key,
        None,
    )


server_env.update(
    {
        "CUDA_VISIBLE_DEVICES":
            "",

        "HF_HUB_OFFLINE":
            "1",

        "TRANSFORMERS_OFFLINE":
            "1",

        "TOKENIZERS_PARALLELISM":
            "false",

        "OMP_NUM_THREADS":
            "4",

        "MKL_NUM_THREADS":
            "4",
    }
)


print("=" * 78)

print(
    "SEPTEMBER 25 — BLOCK 2"
)

print(
    "MULTI-STATE SEEDED CLOSED-LOOP "
    "SMOLVLA EVALUATION"
)

print("=" * 78)


print(
    "\nLaunching persistent SmolVLA CPU server..."
)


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
    env=server_env,
)


def read_response():

    while True:

        line = (
            server.stdout.readline()
        )

        if line == "":
            raise RuntimeError(
                "SmolVLA server terminated "
                "unexpectedly."
            )

        line = line.rstrip()

        if line.startswith(
            MARKER
        ):

            payload = json.loads(
                line[
                    len(MARKER):
                ]
            )

            return payload

        print(
            "[smolvla-server]",
            line,
        )


def request(payload):

    if (
        server.stdin is None
        or server.poll()
        is not None
    ):
        raise RuntimeError(
            "SmolVLA server unavailable."
        )


    server.stdin.write(
        json.dumps(
            payload
        )
        + "\n"
    )

    server.stdin.flush()

    response = (
        read_response()
    )


    if response.get(
        "status"
    ) == "error":

        raise RuntimeError(
            response.get(
                "error"
            )
        )


    return response


ready = read_response()


if ready.get(
    "status"
) != "ready":

    raise RuntimeError(
        f"Unexpected server startup "
        f"response: {ready}"
    )


print(
    "Server ready."
)

print(
    "Model loading seconds:",
    ready[
        "model_loading_seconds"
    ],
)


# ============================================================
# Benchmark setup
# ============================================================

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


all_step_records = []

state_summaries = []


try:

    with tempfile.TemporaryDirectory(
        prefix="day10_smolvla_"
    ) as temp_directory:

        temp_directory = Path(
            temp_directory
        )


        # ====================================================
        # Evaluate each initial state
        # ====================================================

        for state_id in STATE_IDS:

            print(
                "\n"
                + "=" * 78
            )

            print(
                f"STATE {state_id}"
            )

            print(
                "=" * 78
            )


            env, instruction = (
                get_libero_env(
                    task,
                    model_family="openvla",
                    resolution=RESOLUTION,
                )
            )


            try:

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

                    obs, _, _, _ = (
                        env.step(
                            dummy_action
                        )
                    )


                # --------------------------------------------
                # Validate physical reconstruction
                # --------------------------------------------

                initial_eef = np.asarray(
                    obs[
                        "robot0_eef_pos"
                    ],
                    dtype=np.float64,
                )

                initial_quat = np.asarray(
                    obs[
                        "robot0_eef_quat"
                    ],
                    dtype=np.float64,
                )

                initial_gripper = (
                    np.asarray(
                        obs[
                            "robot0_gripper_qpos"
                        ],
                        dtype=np.float64,
                    )
                )


                baseline = (
                    baseline_by_state[
                        state_id
                    ]
                )


                baseline_eef = np.asarray(
                    baseline[
                        "eef_position"
                    ],
                    dtype=np.float64,
                )

                baseline_quat = (
                    np.asarray(
                        baseline[
                            "eef_quaternion"
                        ],
                        dtype=np.float64,
                    )
                )

                baseline_gripper = (
                    np.asarray(
                        baseline[
                            "gripper_qpos"
                        ],
                        dtype=np.float64,
                    )
                )


                physical_match = bool(
                    np.allclose(
                        initial_eef,
                        baseline_eef,
                        atol=1e-12,
                        rtol=0.0,
                    )
                    and
                    np.allclose(
                        initial_quat,
                        baseline_quat,
                        atol=1e-12,
                        rtol=0.0,
                    )
                    and
                    np.allclose(
                        initial_gripper,
                        baseline_gripper,
                        atol=1e-12,
                        rtol=0.0,
                    )
                )


                if not physical_match:

                    raise RuntimeError(
                        f"State {state_id}: "
                        "physical reconstruction "
                        "did not match Block 1."
                    )


                live_agent_hash = (
                    sha256_array(
                        obs[
                            "agentview_image"
                        ]
                    )
                )

                live_wrist_hash = (
                    sha256_array(
                        obs[
                            "robot0_eye_in_hand_image"
                        ]
                    )
                )


                camera_hash_match = bool(
                    live_agent_hash
                    ==
                    baseline[
                        "agentview_sha256"
                    ]
                    and
                    live_wrist_hash
                    ==
                    baseline[
                        "wrist_sha256"
                    ]
                )


                print(
                    "Physical reconstruction:",
                    "PASS",
                )

                print(
                    "Initial RGB hashes match "
                    "Block 1:",
                    camera_hash_match,
                )


                # --------------------------------------------
                # Actual environment action bounds
                # --------------------------------------------

                nested_env = getattr(
                    env,
                    "env",
                    None,
                )


                if nested_env is None:

                    raise RuntimeError(
                        "Nested LIBERO env unavailable."
                    )


                action_low, action_high = (
                    nested_env.action_spec
                )


                action_low = np.asarray(
                    action_low,
                    dtype=np.float64,
                )

                action_high = np.asarray(
                    action_high,
                    dtype=np.float64,
                )


                if (
                    action_low.shape
                    != (7,)
                    or action_high.shape
                    != (7,)
                ):

                    raise RuntimeError(
                        "Unexpected action bounds."
                    )


                state_step_records = []

                initial_position = (
                    initial_eef.copy()
                )


                # --------------------------------------------
                # Closed-loop learned actions
                # --------------------------------------------

                for step_id in range(
                    MAX_LEARNED_STEPS
                ):

                    noise_seed = (
                        NOISE_SEEDS[
                            step_id
                        ]
                    )


                    before_eef = np.asarray(
                        obs[
                            "robot0_eef_pos"
                        ],
                        dtype=np.float64,
                    )


                    before_gripper = (
                        np.asarray(
                            obs[
                                "robot0_gripper_qpos"
                            ],
                            dtype=np.float64,
                        )
                    )


                    agent_hash = (
                        sha256_array(
                            obs[
                                "agentview_image"
                            ]
                        )
                    )

                    wrist_hash = (
                        sha256_array(
                            obs[
                                "robot0_eye_in_hand_image"
                            ]
                        )
                    )


                    observation_path = (
                        temp_directory
                        / (
                            f"state_{state_id:02d}_"
                            f"step_{step_id:03d}.npz"
                        )
                    )


                    np.savez_compressed(
                        observation_path,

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
                            before_eef,

                        eef_quaternion=
                            np.asarray(
                                obs[
                                    "robot0_eef_quat"
                                ],
                                dtype=np.float64,
                            ),

                        gripper_qpos=
                            before_gripper,

                        task_instruction=
                            np.asarray(
                                instruction
                            ),
                    )


                    response = request(
                        {
                            "command":
                                "predict",

                            "observation_path":
                                str(
                                    observation_path
                                ),

                            "noise_seed":
                                int(
                                    noise_seed
                                ),
                        }
                    )


                    raw_action = (
                        np.asarray(
                            response[
                                "raw_model_action"
                            ],
                            dtype=np.float64,
                        )
                    )


                    executed_action = (
                        np.clip(
                            raw_action,
                            action_low,
                            action_high,
                        )
                    )


                    clipped_indices = (
                        np.flatnonzero(
                            raw_action
                            !=
                            executed_action
                        )
                        .astype(int)
                        .tolist()
                    )


                    obs_after, reward, done, info = (
                        env.step(
                            executed_action
                        )
                    )


                    after_eef = np.asarray(
                        obs_after[
                            "robot0_eef_pos"
                        ],
                        dtype=np.float64,
                    )


                    after_gripper = (
                        np.asarray(
                            obs_after[
                                "robot0_gripper_qpos"
                            ],
                            dtype=np.float64,
                        )
                    )


                    displacement = float(
                        np.linalg.norm(
                            after_eef
                            -
                            before_eef
                        )
                    )


                    success = (
                        nested_success(
                            env
                        )
                    )


                    record = {
                        "state_id":
                            state_id,

                        "step_id":
                            step_id,

                        "noise_seed":
                            noise_seed,

                        "noise_sha256":
                            response[
                                "noise_sha256"
                            ],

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

                        "inference_seconds":
                            float(
                                response[
                                    "inference_seconds"
                                ]
                            ),

                        "eef_before":
                            before_eef.tolist(),

                        "eef_after":
                            after_eef.tolist(),

                        "eef_step_displacement_m":
                            displacement,

                        "gripper_before":
                            before_gripper.tolist(),

                        "gripper_after":
                            after_gripper.tolist(),

                        "reward":
                            float(reward),

                        "done":
                            bool(done),

                        "task_success":
                            success,
                    }


                    state_step_records.append(
                        record
                    )

                    all_step_records.append(
                        record
                    )


                    print(
                        f"Step {step_id + 1}/"
                        f"{MAX_LEARNED_STEPS}"
                    )

                    print(
                        "  noise seed:",
                        noise_seed,
                    )

                    print(
                        "  raw action:",
                        raw_action.tolist(),
                    )

                    print(
                        "  clipped indices:",
                        clipped_indices,
                    )

                    print(
                        "  inference seconds:",
                        response[
                            "inference_seconds"
                        ],
                    )

                    print(
                        "  EEF displacement (m):",
                        displacement,
                    )

                    print(
                        "  reward:",
                        float(reward),
                    )

                    print(
                        "  task success:",
                        success,
                    )


                    obs = obs_after


                    if success:

                        print(
                            "Task succeeded; "
                            "stopping state rollout."
                        )

                        break


                # --------------------------------------------
                # State aggregate
                # --------------------------------------------

                final_position = np.asarray(
                    obs[
                        "robot0_eef_pos"
                    ],
                    dtype=np.float64,
                )


                path_length = float(
                    sum(
                        record[
                            "eef_step_displacement_m"
                        ]
                        for record
                        in state_step_records
                    )
                )


                net_displacement = float(
                    np.linalg.norm(
                        final_position
                        -
                        initial_position
                    )
                )


                state_latency = np.asarray(
                    [
                        record[
                            "inference_seconds"
                        ]
                        for record
                        in state_step_records
                    ],
                    dtype=np.float64,
                )


                clipped_components = sum(
                    len(
                        record[
                            "clipped_indices"
                        ]
                    )
                    for record
                    in state_step_records
                )


                final_success = bool(
                    state_step_records[
                        -1
                    ][
                        "task_success"
                    ]
                )


                summary = {
                    "state_id":
                        state_id,

                    "physical_reconstruction_match":
                        physical_match,

                    "initial_camera_hash_match":
                        camera_hash_match,

                    "steps_executed":
                        len(
                            state_step_records
                        ),

                    "final_task_success":
                        final_success,

                    "trajectory_path_length_m":
                        path_length,

                    "net_eef_displacement_m":
                        net_displacement,

                    "mean_inference_seconds":
                        float(
                            state_latency.mean()
                        ),

                    "total_clipped_action_components":
                        clipped_components,
                }


                state_summaries.append(
                    summary
                )


                print(
                    "\nState summary:"
                )

                print(
                    json.dumps(
                        summary,
                        indent=2,
                    )
                )


            finally:

                env.close()


finally:

    try:

        if (
            server.poll()
            is None
        ):

            request(
                {
                    "command":
                        "shutdown"
                }
            )

    except Exception:

        pass


    if (
        server.poll()
        is None
    ):
        server.terminate()


    try:
        server.wait(
            timeout=10
        )

    except subprocess.TimeoutExpired:
        server.kill()


# ============================================================
# Aggregate experiment statistics
# ============================================================

latencies = np.asarray(
    [
        record[
            "inference_seconds"
        ]
        for record
        in all_step_records
    ],
    dtype=np.float64,
)


step_displacements = np.asarray(
    [
        record[
            "eef_step_displacement_m"
        ]
        for record
        in all_step_records
    ],
    dtype=np.float64,
)


path_lengths = np.asarray(
    [
        summary[
            "trajectory_path_length_m"
        ]
        for summary
        in state_summaries
    ],
    dtype=np.float64,
)


net_displacements = np.asarray(
    [
        summary[
            "net_eef_displacement_m"
        ]
        for summary
        in state_summaries
    ],
    dtype=np.float64,
)


success_count = sum(
    int(
        summary[
            "final_task_success"
        ]
    )
    for summary
    in state_summaries
)


total_clipped_components = sum(
    len(
        record[
            "clipped_indices"
        ]
    )
    for record
    in all_step_records
)


# Verify that corresponding steps use identical
# noise tensors across states.

noise_consistency = {}

for step_id, seed in enumerate(
    NOISE_SEEDS
):

    hashes = [
        record[
            "noise_sha256"
        ]
        for record
        in all_step_records
        if record[
            "step_id"
        ]
        == step_id
    ]


    noise_consistency[
        str(step_id)
    ] = {
        "seed":
            seed,

        "num_hashes":
            len(hashes),

        "unique_noise_hashes":
            len(
                set(hashes)
            ),

        "consistent":
            (
                len(
                    set(hashes)
                )
                <= 1
            ),
    }


all_noise_steps_consistent = all(
    item[
        "consistent"
    ]
    for item
    in noise_consistency.values()
)


aggregate = {
    "num_initial_states":
        len(
            STATE_IDS
        ),

    "total_learned_actions_executed":
        len(
            all_step_records
        ),

    "maximum_steps_per_state":
        MAX_LEARNED_STEPS,

    "successful_states":
        success_count,

    "task_success_rate":
        float(
            success_count
            /
            len(
                STATE_IDS
            )
        ),

    "mean_inference_seconds":
        float(
            latencies.mean()
        ),

    "inference_seconds_std":
        float(
            latencies.std(
                ddof=0
            )
        ),

    "mean_eef_step_displacement_m":
        float(
            step_displacements.mean()
        ),

    "mean_trajectory_path_length_m":
        float(
            path_lengths.mean()
        ),

    "trajectory_path_length_std_m":
        float(
            path_lengths.std(
                ddof=0
            )
        ),

    "mean_net_eef_displacement_m":
        float(
            net_displacements.mean()
        ),

    "net_eef_displacement_std_m":
        float(
            net_displacements.std(
                ddof=0
            )
        ),

    "total_clipped_action_components":
        int(
            total_clipped_components
        ),

    "all_corresponding_noise_steps_consistent":
        bool(
            all_noise_steps_consistent
        ),

    "noise_consistency":
        noise_consistency,
}


# ============================================================
# Save JSON
# ============================================================

report = {
    "calendar_date":
        "2026-09-25",

    "catch_up_execution_date":
        "2026-09-26",

    "block":
        2,

    "suite":
        SUITE_NAME,

    "task_id":
        TASK_ID,

    "state_ids":
        STATE_IDS,

    "noise_seed_schedule":
        NOISE_SEEDS,

    "model_server_startup":
        ready,

    "state_summaries":
        state_summaries,

    "steps":
        all_step_records,

    "aggregate":
        aggregate,

    "causal_reasoning_test":
        False,

    "interpretation_scope":
        (
            "This is a seeded multi-state learned-policy "
            "closed-loop baseline. Corresponding control "
            "steps use identical explicit flow-matching "
            "noise across states. It does not test causal "
            "reasoning faithfulness because there is no "
            "independently manipulated reasoning variable."
        ),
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


# ============================================================
# Save CSV
# ============================================================

with open(
    CSV_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "state_id",
            "step_id",
            "noise_seed",
            "noise_sha256",
            "inference_seconds",
            "eef_step_displacement_m",
            "clipped_component_count",
            "reward",
            "task_success",
        ]
    )


    for record in all_step_records:

        writer.writerow(
            [
                record[
                    "state_id"
                ],

                record[
                    "step_id"
                ],

                record[
                    "noise_seed"
                ],

                record[
                    "noise_sha256"
                ],

                record[
                    "inference_seconds"
                ],

                record[
                    "eef_step_displacement_m"
                ],

                len(
                    record[
                        "clipped_indices"
                    ]
                ),

                record[
                    "reward"
                ],

                record[
                    "task_success"
                ],
            ]
        )


# ============================================================
# Final summary
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "MULTI-STATE SEEDED CLOSED-LOOP SUMMARY"
)

print("=" * 78)


print(
    "Initial states:",
    aggregate[
        "num_initial_states"
    ],
)

print(
    "Learned actions executed:",
    aggregate[
        "total_learned_actions_executed"
    ],
)

print(
    "Successful states:",
    aggregate[
        "successful_states"
    ],
)

print(
    "Task success rate:",
    aggregate[
        "task_success_rate"
    ],
)

print(
    "Mean inference seconds:",
    aggregate[
        "mean_inference_seconds"
    ],
)

print(
    "Inference std:",
    aggregate[
        "inference_seconds_std"
    ],
)

print(
    "Mean EEF step displacement (m):",
    aggregate[
        "mean_eef_step_displacement_m"
    ],
)

print(
    "Mean trajectory path length (m):",
    aggregate[
        "mean_trajectory_path_length_m"
    ],
)

print(
    "Mean net EEF displacement (m):",
    aggregate[
        "mean_net_eef_displacement_m"
    ],
)

print(
    "Total clipped components:",
    aggregate[
        "total_clipped_action_components"
    ],
)

print(
    "Corresponding noise tensors "
    "consistent across states:",
    aggregate[
        "all_corresponding_noise_steps_consistent"
    ],
)

print(
    "\nJSON report:",
    REPORT_PATH,
)

print(
    "CSV report:",
    CSV_PATH,
)


if (
    aggregate[
        "num_initial_states"
    ]
    == 5
    and
    aggregate[
        "total_learned_actions_executed"
    ]
    > 0
    and
    aggregate[
        "all_corresponding_noise_steps_consistent"
    ]
):

    print(
        "\nMULTI-STATE SEEDED "
        "CLOSED-LOOP EVALUATION: PASS"
    )

else:

    print(
        "\nMULTI-STATE SEEDED "
        "CLOSED-LOOP EVALUATION: "
        "REQUIRES INVESTIGATION"
    )
