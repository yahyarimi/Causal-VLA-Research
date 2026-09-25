"""
September 25 Catch-Up — Block 1
Multi-state fixed-noise SmolVLA baseline.

For each of five LIBERO-Spatial initial states:

A1 = observation + fixed noise
A2 = identical observation + identical fixed noise
B  = identical observation + alternate noise

No simulator action is executed.

Purpose:
1. Verify fixed-noise reproducibility across multiple states.
2. Quantify same-state sampling-noise sensitivity.
3. Measure cross-state action variation under shared noise.
"""

import csv
import json
import time

from itertools import combinations
from pathlib import Path

import numpy as np
import torch


from lerobot.configs.policies import (
    PreTrainedConfig,
)

from lerobot.envs import (
    make_env_pre_post_processors,
    preprocess_observation,
)

from lerobot.envs.configs import (
    LiberoEnv,
)

from lerobot.policies.factory import (
    make_pre_post_processors,
)

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)


# ============================================================
# Paths
# ============================================================

HOME = Path.home()

PROJECT = (
    HOME / "msc_thesis/project"
)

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

OBS_DIR = (
    PROJECT
    / "outputs/day10/multistate_observations"
)

OUTPUT = (
    PROJECT / "outputs/day10"
)

REPORT_PATH = (
    OUTPUT
    / "multistate_fixed_noise_baseline.json"
)

CSV_PATH = (
    OUTPUT
    / "multistate_fixed_noise_baseline.csv"
)


STATE_IDS = [
    0,
    1,
    2,
    3,
    4,
]


FIXED_NOISE_SEED = 20260924

ALTERNATE_NOISE_SEED = 20260925


torch.set_num_threads(4)


print("=" * 78)

print(
    "SEPTEMBER 25 — BLOCK 1"
)

print(
    "MULTI-STATE FIXED-NOISE SMOLVLA BASELINE"
)

print("=" * 78)


# ============================================================
# Configuration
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


print("\nPolicy configuration:")

print(
    "chunk_size:",
    config.chunk_size,
)

print(
    "n_action_steps:",
    config.n_action_steps,
)

print(
    "max_action_dim:",
    config.max_action_dim,
)

print(
    "num_steps:",
    config.num_steps,
)


# ============================================================
# Processors
# ============================================================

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
        pretrained_path=str(
            RUNTIME
        ),
    )
)


# ============================================================
# Load model once
# ============================================================

print(
    "\nLoading pretrained SmolVLA..."
)


load_start = (
    time.perf_counter()
)


model = SmolVLAPolicy.from_pretrained(
    str(CHECKPOINT),
    config=config,
    local_files_only=True,
    strict=True,
)


model.eval()


model_loading_seconds = (
    time.perf_counter()
    - load_start
)


print(
    "Model loading seconds:",
    model_loading_seconds,
)


# ============================================================
# Observation preprocessing
# ============================================================

def observation_path(
    state_id,
):

    return (
        OBS_DIR
        / (
            f"task_00_"
            f"state_{state_id:02d}.npz"
        )
    )


def load_batch(
    state_id,
):

    path = observation_path(
        state_id
    )


    if not path.is_file():

        raise FileNotFoundError(
            path
        )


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
            "image":
                agentview,

            "image2":
                wrist,
        },

        "robot_state": {
            "eef": {
                "pos":
                    position[
                        None,
                        :
                    ],

                "quat":
                    quaternion[
                        None,
                        :
                    ],
            },

            "gripper": {
                "qpos":
                    gripper[
                        None,
                        :
                    ],
            },
        },
    }


    observation = (
        preprocess_observation(
            raw
        )
    )


    observation[
        "task"
    ] = [
        instruction
    ]


    observation = (
        env_preprocessor(
            observation
        )
    )


    batch = (
        preprocessor(
            observation
        )
    )


    return (
        batch,
        position,
        instruction,
    )


# ============================================================
# Establish exact noise shape
# ============================================================

reference_batch, _, _ = (
    load_batch(
        STATE_IDS[0]
    )
)


state_tensor = (
    reference_batch[
        "observation.state"
    ]
)


noise_shape = (
    state_tensor.shape[0],
    config.chunk_size,
    config.max_action_dim,
)


print(
    "\nFlow-matching noise shape:",
    noise_shape,
)


# Same fixed tensor reused across every state.

torch.manual_seed(
    FIXED_NOISE_SEED
)


fixed_noise = (
    model.model.sample_noise(
        noise_shape,
        state_tensor.device,
    )
)


torch.manual_seed(
    ALTERNATE_NOISE_SEED
)


alternate_noise = (
    model.model.sample_noise(
        noise_shape,
        state_tensor.device,
    )
)


# ============================================================
# Prediction
# ============================================================

def predict(
    state_id,
    noise,
):

    # Reload and preprocess from immutable
    # observation artifact for each condition.
    batch, _, _ = load_batch(
        state_id
    )


    # Prevent action/observation queue state
    # from carrying between conditions.
    model.reset()


    start = (
        time.perf_counter()
    )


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


    elapsed = (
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
            f"Unexpected action shape "
            f"{action.shape}"
        )


    if not np.all(
        np.isfinite(
            action
        )
    ):

        raise RuntimeError(
            "Non-finite action."
        )


    return (
        action,
        normalized_array,
        elapsed,
    )


# ============================================================
# Metrics
# ============================================================

def action_metrics(
    reference,
    comparison,
):

    diff = (
        comparison
        - reference
    )


    return {
        "difference":
            diff.tolist(),

        "action_l2":
            float(
                np.linalg.norm(
                    diff
                )
            ),

        "translation_l2":
            float(
                np.linalg.norm(
                    diff[:3]
                )
            ),

        "rotation_l2":
            float(
                np.linalg.norm(
                    diff[3:6]
                )
            ),

        "gripper_abs_difference":
            float(
                abs(
                    diff[6]
                )
            ),

        "max_abs_difference":
            float(
                np.max(
                    np.abs(
                        diff
                    )
                )
            ),
    }


# ============================================================
# Evaluate five states
# ============================================================

records = []

fixed_actions = {}

all_inference_times = []


for state_id in STATE_IDS:

    print(
        "\n" + "=" * 60
    )

    print(
        f"STATE {state_id}"
    )

    print(
        "=" * 60
    )


    _, eef_position, instruction = (
        load_batch(
            state_id
        )
    )


    print(
        "EEF position:",
        eef_position.tolist(),
    )


    # --------------------------------------------------------
    # A1
    # --------------------------------------------------------

    print(
        "A1: fixed noise"
    )


    a1, a1_norm, t_a1 = predict(
        state_id,
        fixed_noise,
    )


    # --------------------------------------------------------
    # A2
    # --------------------------------------------------------

    print(
        "A2: same fixed noise repeat"
    )


    a2, a2_norm, t_a2 = predict(
        state_id,
        fixed_noise,
    )


    # --------------------------------------------------------
    # B
    # --------------------------------------------------------

    print(
        "B: alternate noise"
    )


    b, b_norm, t_b = predict(
        state_id,
        alternate_noise,
    )


    all_inference_times.extend(
        [
            t_a1,
            t_a2,
            t_b,
        ]
    )


    repeat_metrics = (
        action_metrics(
            a1,
            a2,
        )
    )


    noise_metrics = (
        action_metrics(
            a1,
            b,
        )
    )


    exact_repeat = bool(
        np.array_equal(
            a1,
            a2,
        )
    )


    repeat_atol_1e7 = bool(
        np.allclose(
            a1,
            a2,
            atol=1e-7,
            rtol=0.0,
        )
    )


    print(
        "\nA1:",
        a1.tolist(),
    )


    print(
        "A2:",
        a2.tolist(),
    )


    print(
        "B :",
        b.tolist(),
    )


    print(
        "Exact repeat:",
        exact_repeat,
    )


    print(
        "Noise action L2:",
        noise_metrics[
            "action_l2"
        ],
    )


    print(
        "Noise translation L2:",
        noise_metrics[
            "translation_l2"
        ],
    )


    fixed_actions[
        state_id
    ] = a1


    records.append(
        {
            "state_id":
                state_id,

            "observation_file":
                str(
                    observation_path(
                        state_id
                    )
                ),

            "instruction":
                instruction,

            "eef_position":
                eef_position.tolist(),

            "A1_fixed_noise_action":
                a1.tolist(),

            "A2_fixed_noise_repeat_action":
                a2.tolist(),

            "B_alternate_noise_action":
                b.tolist(),

            "A1_normalized_action":
                a1_norm.tolist(),

            "A2_normalized_action":
                a2_norm.tolist(),

            "B_normalized_action":
                b_norm.tolist(),

            "A1_inference_seconds":
                t_a1,

            "A2_inference_seconds":
                t_a2,

            "B_inference_seconds":
                t_b,

            "exact_repeat":
                exact_repeat,

            "repeat_atol_1e7":
                repeat_atol_1e7,

            "repeat_metrics":
                repeat_metrics,

            "sampling_noise_metrics":
                noise_metrics,
        }
    )


# ============================================================
# Aggregate repeat / noise statistics
# ============================================================

repeat_pass_count = sum(
    int(
        record[
            "repeat_atol_1e7"
        ]
    )
    for record in records
)


noise_action_l2 = np.asarray(
    [
        record[
            "sampling_noise_metrics"
        ][
            "action_l2"
        ]
        for record in records
    ],
    dtype=np.float64,
)


noise_translation_l2 = np.asarray(
    [
        record[
            "sampling_noise_metrics"
        ][
            "translation_l2"
        ]
        for record in records
    ],
    dtype=np.float64,
)


noise_rotation_l2 = np.asarray(
    [
        record[
            "sampling_noise_metrics"
        ][
            "rotation_l2"
        ]
        for record in records
    ],
    dtype=np.float64,
)


noise_gripper_difference = np.asarray(
    [
        record[
            "sampling_noise_metrics"
        ][
            "gripper_abs_difference"
        ]
        for record in records
    ],
    dtype=np.float64,
)


# ============================================================
# Cross-state variation with FIXED noise
# ============================================================

cross_state_pairs = []


for left_id, right_id in combinations(
    STATE_IDS,
    2,
):

    metrics = action_metrics(
        fixed_actions[
            left_id
        ],
        fixed_actions[
            right_id
        ],
    )


    cross_state_pairs.append(
        {
            "left_state":
                left_id,

            "right_state":
                right_id,

            **metrics,
        }
    )


cross_state_action_l2 = np.asarray(
    [
        pair[
            "action_l2"
        ]
        for pair in cross_state_pairs
    ],
    dtype=np.float64,
)


cross_state_translation_l2 = (
    np.asarray(
        [
            pair[
                "translation_l2"
            ]
            for pair in cross_state_pairs
        ],
        dtype=np.float64,
    )
)


# ============================================================
# Fixed-noise action dispersion
# ============================================================

fixed_matrix = np.stack(
    [
        fixed_actions[
            state_id
        ]
        for state_id in STATE_IDS
    ],
    axis=0,
)


action_component_mean = (
    fixed_matrix.mean(
        axis=0
    )
)


action_component_std = (
    fixed_matrix.std(
        axis=0,
        ddof=0,
    )
)


# ============================================================
# Inference latency
# ============================================================

all_inference_times = np.asarray(
    all_inference_times,
    dtype=np.float64,
)


# ============================================================
# Aggregate output
# ============================================================

aggregate = {
    "num_states":
        len(
            STATE_IDS
        ),

    "num_model_inferences":
        int(
            len(
                all_inference_times
            )
        ),

    "fixed_noise_seed":
        FIXED_NOISE_SEED,

    "alternate_noise_seed":
        ALTERNATE_NOISE_SEED,

    "noise_shape":
        list(
            noise_shape
        ),

    "repeat_pass_count":
        int(
            repeat_pass_count
        ),

    "all_states_repeat_atol_1e7":
        bool(
            repeat_pass_count
            == len(
                STATE_IDS
            )
        ),

    "sampling_noise_action_l2_mean":
        float(
            noise_action_l2.mean()
        ),

    "sampling_noise_action_l2_std":
        float(
            noise_action_l2.std(
                ddof=0
            )
        ),

    "sampling_noise_action_l2_min":
        float(
            noise_action_l2.min()
        ),

    "sampling_noise_action_l2_max":
        float(
            noise_action_l2.max()
        ),

    "sampling_noise_translation_l2_mean":
        float(
            noise_translation_l2.mean()
        ),

    "sampling_noise_rotation_l2_mean":
        float(
            noise_rotation_l2.mean()
        ),

    "sampling_noise_gripper_abs_difference_mean":
        float(
            noise_gripper_difference.mean()
        ),

    "cross_state_pair_count":
        len(
            cross_state_pairs
        ),

    "fixed_noise_cross_state_action_l2_mean":
        float(
            cross_state_action_l2.mean()
        ),

    "fixed_noise_cross_state_action_l2_std":
        float(
            cross_state_action_l2.std(
                ddof=0
            )
        ),

    "fixed_noise_cross_state_action_l2_min":
        float(
            cross_state_action_l2.min()
        ),

    "fixed_noise_cross_state_action_l2_max":
        float(
            cross_state_action_l2.max()
        ),

    "fixed_noise_cross_state_translation_l2_mean":
        float(
            cross_state_translation_l2.mean()
        ),

    "fixed_noise_action_component_mean":
        action_component_mean.tolist(),

    "fixed_noise_action_component_std":
        action_component_std.tolist(),

    "inference_seconds_mean":
        float(
            all_inference_times.mean()
        ),

    "inference_seconds_std":
        float(
            all_inference_times.std(
                ddof=0
            )
        ),

    "inference_seconds_min":
        float(
            all_inference_times.min()
        ),

    "inference_seconds_max":
        float(
            all_inference_times.max()
        ),
}


# ============================================================
# Print summary
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "MULTI-STATE BASELINE SUMMARY"
)

print("=" * 78)


print(
    "States:",
    aggregate[
        "num_states"
    ],
)


print(
    "Model inferences:",
    aggregate[
        "num_model_inferences"
    ],
)


print(
    "Fixed-noise reproducibility:",
    f"{repeat_pass_count}/"
    f"{len(STATE_IDS)}",
)


print(
    "\nSampling-noise action L2:"
)

print(
    "mean =",
    aggregate[
        "sampling_noise_action_l2_mean"
    ],
)

print(
    "std  =",
    aggregate[
        "sampling_noise_action_l2_std"
    ],
)

print(
    "min  =",
    aggregate[
        "sampling_noise_action_l2_min"
    ],
)

print(
    "max  =",
    aggregate[
        "sampling_noise_action_l2_max"
    ],
)


print(
    "\nFixed-noise cross-state action L2:"
)

print(
    "mean =",
    aggregate[
        "fixed_noise_cross_state_action_l2_mean"
    ],
)

print(
    "std  =",
    aggregate[
        "fixed_noise_cross_state_action_l2_std"
    ],
)

print(
    "min  =",
    aggregate[
        "fixed_noise_cross_state_action_l2_min"
    ],
)

print(
    "max  =",
    aggregate[
        "fixed_noise_cross_state_action_l2_max"
    ],
)


print(
    "\nInference time:"
)

print(
    "mean =",
    aggregate[
        "inference_seconds_mean"
    ],
)

print(
    "std  =",
    aggregate[
        "inference_seconds_std"
    ],
)


# ============================================================
# Save JSON
# ============================================================

report = {
    "calendar_date":
        "2026-09-25",

    "catch_up_execution_date":
        "2026-09-26",

    "block":
        1,

    "checkpoint":
        "HuggingFaceVLA/smolvla_libero",

    "state_ids":
        STATE_IDS,

    "model_loading_seconds":
        model_loading_seconds,

    "records":
        records,

    "cross_state_pairs":
        cross_state_pairs,

    "aggregate":
        aggregate,

    "simulator_actions_executed":
        0,

    "causal_reasoning_test":
        False,

    "cross_session_rendering_caveat":
        (
            "Day-10 state 0 reproduced the physical "
            "robot state exactly but did not reproduce "
            "Day-8/Day-9 RGB pixels bit-exactly. "
            "All paired inference conditions in this "
            "experiment use the same archived observation "
            "artifact, preventing cross-session rendering "
            "variation from entering a pair."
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

    writer = csv.writer(
        f
    )


    writer.writerow(
        [
            "state_id",
            "repeat_exact",
            "noise_action_l2",
            "noise_translation_l2",
            "noise_rotation_l2",
            "noise_gripper_abs_diff",
            "A1_seconds",
            "A2_seconds",
            "B_seconds",
        ]
    )


    for record in records:

        writer.writerow(
            [
                record[
                    "state_id"
                ],

                record[
                    "exact_repeat"
                ],

                record[
                    "sampling_noise_metrics"
                ][
                    "action_l2"
                ],

                record[
                    "sampling_noise_metrics"
                ][
                    "translation_l2"
                ],

                record[
                    "sampling_noise_metrics"
                ][
                    "rotation_l2"
                ],

                record[
                    "sampling_noise_metrics"
                ][
                    "gripper_abs_difference"
                ],

                record[
                    "A1_inference_seconds"
                ],

                record[
                    "A2_inference_seconds"
                ],

                record[
                    "B_inference_seconds"
                ],
            ]
        )


print(
    "\nJSON report:",
    REPORT_PATH,
)

print(
    "CSV report:",
    CSV_PATH,
)


if aggregate[
    "all_states_repeat_atol_1e7"
]:

    print(
        "\nMULTI-STATE FIXED-NOISE "
        "REPRODUCIBILITY: PASS"
    )

else:

    print(
        "\nMULTI-STATE FIXED-NOISE "
        "REPRODUCIBILITY: "
        "REQUIRES INVESTIGATION"
    )
