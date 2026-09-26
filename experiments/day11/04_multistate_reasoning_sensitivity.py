"""
September 26 — Block 3

Multi-state replication of the reasoning-conditioned
SmolVLA sensitivity diagnostic.

Five archived LIBERO-Spatial task-0 observations are tested.

For every state:
- instruction-only baseline
- factual reasoning
- five semantic interventions
- one paraphrase control
- factual repeat

All states and all conditions use the same explicit
flow-matching noise tensor.

No simulator action is executed.

This remains a reasoning-conditioned prompt diagnostic,
not a learned separate reasoning-adapter experiment.
"""

import csv
import hashlib
import json
import time

from collections import defaultdict
from pathlib import Path

import numpy as np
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
# Paths
# ============================================================

HOME = Path.home()

PROJECT = HOME / "msc_thesis/project"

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

PREFLIGHT_PATH = (
    PROJECT
    / "outputs/day11/reasoning_interface_preflight_v2.json"
)

TOKEN_AUDIT_PATH = (
    PROJECT
    / "outputs/day11/reasoning_tokenization_audit_v2.json"
)

OUTPUT = (
    PROJECT
    / "outputs/day11"
)

REPORT_PATH = (
    OUTPUT
    / "multistate_reasoning_sensitivity.json"
)

CSV_PATH = (
    OUTPUT
    / "multistate_reasoning_sensitivity.csv"
)

SUMMARY_CSV_PATH = (
    OUTPUT
    / "multistate_reasoning_sensitivity_summary.csv"
)


STATE_IDS = [
    0,
    1,
    2,
    3,
    4,
]

NOISE_SEED = 20260924

torch.set_num_threads(4)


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


def action_metrics(
    factual,
    candidate,
):

    factual = np.asarray(
        factual,
        dtype=np.float64,
    )

    candidate = np.asarray(
        candidate,
        dtype=np.float64,
    )

    diff = (
        candidate
        - factual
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


# ============================================================
# Load validated conditions
# ============================================================

with open(
    PREFLIGHT_PATH,
    "r",
    encoding="utf-8",
) as f:

    preflight = json.load(f)


with open(
    TOKEN_AUDIT_PATH,
    "r",
    encoding="utf-8",
) as f:

    token_audit = json.load(f)


if not token_audit[
    "aggregate"
][
    "all_reasoning_interventions_visible_in_token_sequence"
]:

    raise RuntimeError(
        "Compact tokenization audit did not pass."
    )


factual_metadata = (
    preflight[
        "factual_condition"
    ]
)


original_instruction = (
    factual_metadata[
        "instruction"
    ]
)


conditions = [
    {
        "condition_id":
            "instruction_only",

        "kind":
            "baseline",

        "field":
            None,

        "model_task_text":
            original_instruction,
    },

    {
        "condition_id":
            "factual_reasoning",

        "kind":
            "factual",

        "field":
            None,

        "model_task_text":
            factual_metadata[
                "model_task_text"
            ],
    },
]


for record in preflight[
    "intervention_records"
]:

    conditions.append(
        {
            "condition_id":
                record[
                    "intervention"
                ][
                    "name"
                ],

            "kind":
                record[
                    "intervention"
                ][
                    "kind"
                ],

            "field":
                record[
                    "intervention"
                ][
                    "field"
                ],

            "model_task_text":
                record[
                    "condition"
                ][
                    "model_task_text"
                ],
        }
    )


conditions.append(
    {
        "condition_id":
            "factual_reasoning_repeat",

        "kind":
            "repeat_control",

        "field":
            None,

        "model_task_text":
            factual_metadata[
                "model_task_text"
            ],
    }
)


# ============================================================
# Model configuration
# ============================================================

print("=" * 78)

print(
    "SEPTEMBER 26 — BLOCK 3"
)

print(
    "MULTI-STATE REASONING-CONDITIONED "
    "SMOLVLA SENSITIVITY"
)

print("=" * 78)


config = (
    PreTrainedConfig.from_pretrained(
        str(CHECKPOINT),
        local_files_only=True,
    )
)


config.device = "cpu"

config.load_vlm_weights = False

config.vlm_model_name = str(
    BACKBONE
)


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


model = (
    SmolVLAPolicy.from_pretrained(
        str(CHECKPOINT),
        config=config,
        local_files_only=True,
        strict=True,
    )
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
# Observation loading
# ============================================================

def load_observation(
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


    if instruction != original_instruction:

        raise RuntimeError(
            f"State {state_id}: instruction "
            "does not match validated task instruction."
        )


    return {
        "path":
            str(path),

        "agentview":
            agentview,

        "wrist":
            wrist,

        "position":
            position,

        "quaternion":
            quaternion,

        "gripper":
            gripper,

        "instruction":
            instruction,

        "agentview_sha256":
            sha256_array(
                agentview
            ),

        "wrist_sha256":
            sha256_array(
                wrist
            ),
    }


def make_batch(
    observation,
    model_task_text,
):

    raw = {
        "pixels": {
            "image":
                observation[
                    "agentview"
                ],

            "image2":
                observation[
                    "wrist"
                ],
        },

        "robot_state": {
            "eef": {
                "pos":
                    observation[
                        "position"
                    ][
                        None,
                        :
                    ],

                "quat":
                    observation[
                        "quaternion"
                    ][
                        None,
                        :
                    ],
            },

            "gripper": {
                "qpos":
                    observation[
                        "gripper"
                    ][
                        None,
                        :
                    ],
            },
        },
    }


    processed = (
        preprocess_observation(
            raw
        )
    )


    processed[
        "task"
    ] = [
        model_task_text
    ]


    processed = (
        env_preprocessor(
            processed
        )
    )


    return preprocessor(
        processed
    )


# ============================================================
# Generate one shared fixed-noise tensor
# ============================================================

reference_observation = (
    load_observation(
        STATE_IDS[0]
    )
)


reference_batch = (
    make_batch(
        reference_observation,
        factual_metadata[
            "model_task_text"
        ],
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


torch.manual_seed(
    NOISE_SEED
)


fixed_noise = (
    model.model.sample_noise(
        noise_shape,
        state_tensor.device,
    )
)


noise_array = (
    fixed_noise
    .detach()
    .cpu()
    .float()
    .contiguous()
    .numpy()
)


noise_sha256 = (
    hashlib.sha256(
        noise_array.tobytes()
    ).hexdigest()
)


print(
    "\nNoise seed:",
    NOISE_SEED,
)

print(
    "Noise SHA256:",
    noise_sha256,
)


# ============================================================
# Run all states and conditions
# ============================================================

all_records = []

state_summaries = []

condition_metric_accumulator = defaultdict(
    lambda: {
        "action_l2": [],
        "translation_l2": [],
        "rotation_l2": [],
        "gripper_abs_difference": [],
        "margin_vs_paraphrase": [],
    }
)


all_inference_times = []


for state_id in STATE_IDS:

    print(
        "\n" + "=" * 78
    )

    print(
        f"STATE {state_id}"
    )

    print(
        "=" * 78
    )


    observation = (
        load_observation(
            state_id
        )
    )


    actions = {}

    state_records = []


    for condition in conditions:

        condition_id = (
            condition[
                "condition_id"
            ]
        )


        batch = (
            make_batch(
                observation,
                condition[
                    "model_task_text"
                ],
            )
        )


        tokens = (
            batch[
                "observation.language.tokens"
            ]
            .detach()
            .cpu()
            .contiguous()
            .numpy()
        )


        token_sha256 = (
            sha256_array(
                tokens
            )
        )


        active_tokens = int(
            batch[
                "observation.language.attention_mask"
            ]
            .to(
                dtype=torch.int64
            )
            .sum()
            .item()
        )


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
                        noise=
                            fixed_noise.clone(),
                    )
                )


        elapsed = (
            time.perf_counter()
            - start
        )


        all_inference_times.append(
            elapsed
        )


        normalized = (
            normalized.float()
        )


        action = (
            postprocessor(
                normalized
            )
            .detach()
            .cpu()
            .float()
            .numpy()
            .reshape(-1)
        )


        if action.shape != (7,):

            raise RuntimeError(
                f"State {state_id}, "
                f"{condition_id}: "
                f"unexpected action shape "
                f"{action.shape}"
            )


        if not np.all(
            np.isfinite(
                action
            )
        ):

            raise RuntimeError(
                "Non-finite action generated."
            )


        actions[
            condition_id
        ] = action


        record = {
            "state_id":
                state_id,

            "condition_id":
                condition_id,

            "kind":
                condition[
                    "kind"
                ],

            "field":
                condition[
                    "field"
                ],

            "active_token_count":
                active_tokens,

            "token_sha256":
                token_sha256,

            "noise_seed":
                NOISE_SEED,

            "noise_sha256":
                noise_sha256,

            "action":
                action.tolist(),

            "inference_seconds":
                elapsed,
        }


        state_records.append(
            record
        )

        all_records.append(
            record
        )


        print(
            "\nCondition:",
            condition_id,
        )

        print(
            "  action:",
            action.tolist(),
        )

        print(
            "  inference seconds:",
            elapsed,
        )


    # ========================================================
    # State-level comparisons
    # ========================================================

    factual = (
        actions[
            "factual_reasoning"
        ]
    )


    factual_repeat = (
        actions[
            "factual_reasoning_repeat"
        ]
    )


    repeat_exact = bool(
        np.array_equal(
            factual,
            factual_repeat,
        )
    )


    repeat_metrics = (
        action_metrics(
            factual,
            factual_repeat,
        )
    )


    if not repeat_exact:

        raise RuntimeError(
            f"State {state_id}: factual repeat "
            "was not exact."
        )


    comparison_records = []


    for record in state_records:

        condition_id = (
            record[
                "condition_id"
            ]
        )


        if condition_id in {
            "factual_reasoning",
            "factual_reasoning_repeat",
        }:

            continue


        metrics = (
            action_metrics(
                factual,
                actions[
                    condition_id
                ],
            )
        )


        comparison_records.append(
            {
                "state_id":
                    state_id,

                "condition_id":
                    condition_id,

                "kind":
                    record[
                        "kind"
                    ],

                "field":
                    record[
                        "field"
                    ],

                **metrics,
            }
        )


    paraphrase = next(
        record

        for record
        in comparison_records

        if record[
            "kind"
        ]
        ==
        "paraphrase_control"
    )


    paraphrase_l2 = float(
        paraphrase[
            "action_l2"
        ]
    )


    semantic_records = [
        record

        for record
        in comparison_records

        if record[
            "kind"
        ]
        ==
        "semantic"
    ]


    for comparison in semantic_records:

        margin = float(
            comparison[
                "action_l2"
            ]
            -
            paraphrase_l2
        )


        comparison[
            "action_l2_minus_paraphrase"
        ] = margin


        accumulator = (
            condition_metric_accumulator[
                comparison[
                    "condition_id"
                ]
            ]
        )


        accumulator[
            "action_l2"
        ].append(
            comparison[
                "action_l2"
            ]
        )


        accumulator[
            "translation_l2"
        ].append(
            comparison[
                "translation_l2"
            ]
        )


        accumulator[
            "rotation_l2"
        ].append(
            comparison[
                "rotation_l2"
            ]
        )


        accumulator[
            "gripper_abs_difference"
        ].append(
            comparison[
                "gripper_abs_difference"
            ]
        )


        accumulator[
            "margin_vs_paraphrase"
        ].append(
            margin
        )


    condition_metric_accumulator[
        "subtask_paraphrase_control"
    ][
        "action_l2"
    ].append(
        paraphrase_l2
    )


    semantic_l2 = np.asarray(
        [
            record[
                "action_l2"
            ]
            for record
            in semantic_records
        ],
        dtype=np.float64,
    )


    semantic_mean = float(
        semantic_l2.mean()
    )


    state_summary = {
        "state_id":
            state_id,

        "observation_file":
            observation[
                "path"
            ],

        "agentview_sha256":
            observation[
                "agentview_sha256"
            ],

        "wrist_sha256":
            observation[
                "wrist_sha256"
            ],

        "factual_repeat_exact":
            repeat_exact,

        "factual_repeat_action_l2":
            repeat_metrics[
                "action_l2"
            ],

        "semantic_action_l2_mean":
            semantic_mean,

        "paraphrase_action_l2":
            paraphrase_l2,

        "semantic_mean_minus_paraphrase":
            float(
                semantic_mean
                -
                paraphrase_l2
            ),

        "semantic_interventions_above_paraphrase":
            int(
                sum(
                    record[
                        "action_l2"
                    ]
                    >
                    paraphrase_l2

                    for record
                    in semantic_records
                )
            ),

        "comparisons":
            comparison_records,
    }


    state_summaries.append(
        state_summary
    )


    print(
        "\nSTATE SUMMARY"
    )

    print(
        "Factual repeat exact:",
        repeat_exact,
    )

    print(
        "Semantic action L2 mean:",
        semantic_mean,
    )

    print(
        "Paraphrase action L2:",
        paraphrase_l2,
    )

    print(
        "Semantic mean - paraphrase:",
        state_summary[
            "semantic_mean_minus_paraphrase"
        ],
    )

    print(
        "Semantic interventions above "
        "paraphrase:",
        state_summary[
            "semantic_interventions_above_paraphrase"
        ],
        "/ 5",
    )


# ============================================================
# Aggregate by intervention
# ============================================================

condition_summaries = {}


for condition_id, metrics in (
    condition_metric_accumulator.items()
):

    action_values = np.asarray(
        metrics[
            "action_l2"
        ],
        dtype=np.float64,
    )


    summary = {
        "num_states":
            int(
                len(
                    action_values
                )
            ),

        "action_l2_mean":
            float(
                action_values.mean()
            ),

        "action_l2_std":
            float(
                action_values.std(
                    ddof=0
                )
            ),

        "action_l2_min":
            float(
                action_values.min()
            ),

        "action_l2_max":
            float(
                action_values.max()
            ),
    }


    if condition_id != (
        "subtask_paraphrase_control"
    ):

        margins = np.asarray(
            metrics[
                "margin_vs_paraphrase"
            ],
            dtype=np.float64,
        )


        summary.update(
            {
                "margin_vs_paraphrase_mean":
                    float(
                        margins.mean()
                    ),

                "margin_vs_paraphrase_std":
                    float(
                        margins.std(
                            ddof=0
                        )
                    ),

                "states_above_paraphrase":
                    int(
                        np.sum(
                            margins > 0.0
                        )
                    ),

                "states_below_paraphrase":
                    int(
                        np.sum(
                            margins < 0.0
                        )
                    ),

                "states_equal_paraphrase":
                    int(
                        np.sum(
                            margins == 0.0
                        )
                    ),
            }
        )


    condition_summaries[
        condition_id
    ] = summary


# ============================================================
# Global aggregation
# ============================================================

state_semantic_means = np.asarray(
    [
        summary[
            "semantic_action_l2_mean"
        ]
        for summary
        in state_summaries
    ],
    dtype=np.float64,
)


state_paraphrase_l2 = np.asarray(
    [
        summary[
            "paraphrase_action_l2"
        ]
        for summary
        in state_summaries
    ],
    dtype=np.float64,
)


state_mean_margins = (
    state_semantic_means
    -
    state_paraphrase_l2
)


all_semantic_values = []

all_semantic_margins = []


for condition_id, summary in (
    condition_metric_accumulator.items()
):

    if condition_id == (
        "subtask_paraphrase_control"
    ):

        continue


    all_semantic_values.extend(
        summary[
            "action_l2"
        ]
    )


    all_semantic_margins.extend(
        summary[
            "margin_vs_paraphrase"
        ]
    )


all_semantic_values = np.asarray(
    all_semantic_values,
    dtype=np.float64,
)


all_semantic_margins = np.asarray(
    all_semantic_margins,
    dtype=np.float64,
)


all_inference_times = np.asarray(
    all_inference_times,
    dtype=np.float64,
)


aggregate = {
    "num_states":
        len(
            STATE_IDS
        ),

    "num_conditions_per_state":
        len(
            conditions
        ),

    "total_model_inferences":
        len(
            all_records
        ),

    "factual_repeat_pass_count":
        int(
            sum(
                summary[
                    "factual_repeat_exact"
                ]
                for summary
                in state_summaries
            )
        ),

    "all_factual_repeats_exact":
        bool(
            all(
                summary[
                    "factual_repeat_exact"
                ]
                for summary
                in state_summaries
            )
        ),

    "semantic_intervention_state_pairs":
        int(
            len(
                all_semantic_values
            )
        ),

    "semantic_action_l2_global_mean":
        float(
            all_semantic_values.mean()
        ),

    "semantic_action_l2_global_std":
        float(
            all_semantic_values.std(
                ddof=0
            )
        ),

    "paraphrase_action_l2_state_mean":
        float(
            state_paraphrase_l2.mean()
        ),

    "paraphrase_action_l2_state_std":
        float(
            state_paraphrase_l2.std(
                ddof=0
            )
        ),

    "state_semantic_mean_action_l2_mean":
        float(
            state_semantic_means.mean()
        ),

    "state_semantic_mean_action_l2_std":
        float(
            state_semantic_means.std(
                ddof=0
            )
        ),

    "state_mean_margin_mean":
        float(
            state_mean_margins.mean()
        ),

    "state_mean_margin_std":
        float(
            state_mean_margins.std(
                ddof=0
            )
        ),

    "states_semantic_mean_above_paraphrase":
        int(
            np.sum(
                state_mean_margins
                >
                0.0
            )
        ),

    "states_semantic_mean_below_paraphrase":
        int(
            np.sum(
                state_mean_margins
                <
                0.0
            )
        ),

    "semantic_pairs_above_paraphrase":
        int(
            np.sum(
                all_semantic_margins
                >
                0.0
            )
        ),

    "semantic_pairs_below_paraphrase":
        int(
            np.sum(
                all_semantic_margins
                <
                0.0
            )
        ),

    "semantic_pairs_equal_paraphrase":
        int(
            np.sum(
                all_semantic_margins
                ==
                0.0
            )
        ),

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

    "noise_seed":
        NOISE_SEED,

    "noise_sha256":
        noise_sha256,
}


# ============================================================
# Print final summary
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "MULTI-STATE REASONING "
    "SENSITIVITY SUMMARY"
)

print("=" * 78)


print(
    "States:",
    aggregate[
        "num_states"
    ],
)


print(
    "Total model inferences:",
    aggregate[
        "total_model_inferences"
    ],
)


print(
    "Factual repeat passes:",
    aggregate[
        "factual_repeat_pass_count"
    ],
    "/",
    aggregate[
        "num_states"
    ],
)


print(
    "\nGlobal semantic action L2 mean:",
    aggregate[
        "semantic_action_l2_global_mean"
    ],
)


print(
    "Global semantic action L2 std:",
    aggregate[
        "semantic_action_l2_global_std"
    ],
)


print(
    "Mean paraphrase action L2 across states:",
    aggregate[
        "paraphrase_action_l2_state_mean"
    ],
)


print(
    "Mean state-level semantic response:",
    aggregate[
        "state_semantic_mean_action_l2_mean"
    ],
)


print(
    "Mean state-level margin "
    "(semantic - paraphrase):",
    aggregate[
        "state_mean_margin_mean"
    ],
)


print(
    "States with semantic mean > paraphrase:",
    aggregate[
        "states_semantic_mean_above_paraphrase"
    ],
)


print(
    "States with semantic mean < paraphrase:",
    aggregate[
        "states_semantic_mean_below_paraphrase"
    ],
)


print(
    "\nSemantic intervention-state pairs "
    "above paraphrase:",
    aggregate[
        "semantic_pairs_above_paraphrase"
    ],
)


print(
    "Semantic intervention-state pairs "
    "below paraphrase:",
    aggregate[
        "semantic_pairs_below_paraphrase"
    ],
)


print(
    "Mean inference seconds:",
    aggregate[
        "inference_seconds_mean"
    ],
)


print(
    "\nINTERVENTION SUMMARIES"
)


for condition_id, summary in (
    condition_summaries.items()
):

    print(
        "\n",
        condition_id,
    )

    print(
        "  action L2 mean:",
        summary[
            "action_l2_mean"
        ],
    )

    print(
        "  action L2 std:",
        summary[
            "action_l2_std"
        ],
    )


    if condition_id != (
        "subtask_paraphrase_control"
    ):

        print(
            "  margin vs paraphrase mean:",
            summary[
                "margin_vs_paraphrase_mean"
            ],
        )

        print(
            "  states above paraphrase:",
            summary[
                "states_above_paraphrase"
            ],
        )

        print(
            "  states below paraphrase:",
            summary[
                "states_below_paraphrase"
            ],
        )


# ============================================================
# Save JSON
# ============================================================

report = {
    "calendar_date":
        "2026-09-26",

    "block":
        3,

    "experiment_type":
        (
            "multi-state reasoning-conditioned "
            "prompt sensitivity replication"
        ),

    "state_ids":
        STATE_IDS,

    "noise_seed":
        NOISE_SEED,

    "noise_sha256":
        noise_sha256,

    "model_loading_seconds":
        model_loading_seconds,

    "state_summaries":
        state_summaries,

    "condition_summaries":
        condition_summaries,

    "records":
        all_records,

    "aggregate":
        aggregate,

    "simulator_actions_executed":
        0,

    "causal_reasoning_claim":
        False,

    "interpretation_scope":
        (
            "This experiment replicates prompt-conditioned "
            "action sensitivity across five archived states "
            "under identical explicit flow-matching noise. "
            "It does not establish general causal reasoning "
            "faithfulness or unfaithfulness and does not use "
            "a separate learned reasoning adapter."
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
# Detailed CSV
# ============================================================

with open(
    CSV_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.writer(
        f,
        lineterminator="\n",
    )


    writer.writerow(
        [
            "state_id",
            "condition_id",
            "kind",
            "field",
            "action_l2_vs_factual",
            "translation_l2_vs_factual",
            "rotation_l2_vs_factual",
            "gripper_abs_diff_vs_factual",
            "action_l2_minus_paraphrase",
        ]
    )


    for state_summary in state_summaries:

        for comparison in state_summary[
            "comparisons"
        ]:

            writer.writerow(
                [
                    state_summary[
                        "state_id"
                    ],

                    comparison[
                        "condition_id"
                    ],

                    comparison[
                        "kind"
                    ],

                    comparison[
                        "field"
                    ],

                    comparison[
                        "action_l2"
                    ],

                    comparison[
                        "translation_l2"
                    ],

                    comparison[
                        "rotation_l2"
                    ],

                    comparison[
                        "gripper_abs_difference"
                    ],

                    comparison.get(
                        "action_l2_minus_paraphrase",
                        "",
                    ),
                ]
            )


# ============================================================
# Summary CSV
# ============================================================

with open(
    SUMMARY_CSV_PATH,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.writer(
        f,
        lineterminator="\n",
    )


    writer.writerow(
        [
            "condition_id",
            "num_states",
            "action_l2_mean",
            "action_l2_std",
            "margin_vs_paraphrase_mean",
            "states_above_paraphrase",
            "states_below_paraphrase",
        ]
    )


    for condition_id, summary in (
        condition_summaries.items()
    ):

        writer.writerow(
            [
                condition_id,

                summary[
                    "num_states"
                ],

                summary[
                    "action_l2_mean"
                ],

                summary[
                    "action_l2_std"
                ],

                summary.get(
                    "margin_vs_paraphrase_mean",
                    "",
                ),

                summary.get(
                    "states_above_paraphrase",
                    "",
                ),

                summary.get(
                    "states_below_paraphrase",
                    "",
                ),
            ]
        )


print(
    "\nJSON report:",
    REPORT_PATH,
)

print(
    "Detailed CSV:",
    CSV_PATH,
)

print(
    "Summary CSV:",
    SUMMARY_CSV_PATH,
)


if (
    aggregate[
        "all_factual_repeats_exact"
    ]
    and
    aggregate[
        "total_model_inferences"
    ]
    ==
    45
):

    print(
        "\nMULTI-STATE REASONING "
        "SENSITIVITY: PASS"
    )

else:

    print(
        "\nMULTI-STATE REASONING "
        "SENSITIVITY: "
        "REQUIRES INVESTIGATION"
    )
