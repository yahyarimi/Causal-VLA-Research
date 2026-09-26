"""
September 26 — Block 4, Stage 2

Multi-state same-length, token-localized surface-control
experiment for SmolVLA.

Five semantics-preserving surface controls are evaluated
across five archived LIBERO-Spatial task-0 states.

All prompts have the same total language-token count as the
factual reasoning condition.

Controls are compared against:
1. the factual reasoning action in this run;
2. the exact factual actions from Block 3;
3. semantic intervention responses already measured in Block 3.

No simulator actions are executed.
"""

import hashlib
import json
import time
import sys

from pathlib import Path

import numpy as np
import torch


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

BLOCK3_PATH = (
    PROJECT
    / "outputs/day11/multistate_reasoning_sensitivity.json"
)

OUTPUT = (
    PROJECT
    / "outputs/day11"
)

REPORT_PATH = (
    OUTPUT
    / "multistate_matched_surface_controls.json"
)


sys.path.insert(
    0,
    str(PROJECT),
)


# ============================================================
# Project imports
# ============================================================

from src.reasoning.reasoning_state import (
    InferenceCondition,
    ReasoningValue,
)

from src.reasoning.libero_task0_conditions import (
    FACTUAL_CONDITION,
    FACTUAL_REASONING,
    INSTRUCTION,
    NOISE_SEED,
    OBSERVATION_ID,
)


# ============================================================
# LeRobot imports
# ============================================================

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


STATE_IDS = [0, 1, 2, 3, 4]

torch.set_num_threads(4)


# ============================================================
# Pre-registered matched controls
# ============================================================

CONTROL_SPECS = [
    {
        "condition_id":
            "surface_q_advance",

        "field":
            "q_t",

        "text":
            "advance",

        "expected_changed_tokens":
            1,
    },

    {
        "condition_id":
            "surface_u_advance_gripper_open",

        "field":
            "u_t",

        "text":
            "advance gripper open",

        "expected_changed_tokens":
            1,
    },

    {
        "condition_id":
            "surface_g_prepared_grasp",

        "field":
            "g_t",

        "text":
            "prepared grasp",

        "expected_changed_tokens":
            1,
    },

    {
        "condition_id":
            "surface_g_ready_gripping",

        "field":
            "g_t",

        "text":
            "ready gripping",

        "expected_changed_tokens":
            1,
    },

    {
        "condition_id":
            "surface_g_grasp_ready",

        "field":
            "g_t",

        "text":
            "grasp ready",

        "expected_changed_tokens":
            2,
    },
]


# ============================================================
# Helpers
# ============================================================

def sha256_array(
    array,
):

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

        "difference":
            diff.tolist(),
    }


def obs_path(
    state_id,
):

    return (
        OBS_DIR
        / f"task_00_state_{state_id:02d}.npz"
    )


# ============================================================
# Load Block-3 evidence
# ============================================================

with open(
    BLOCK3_PATH,
    "r",
    encoding="utf-8",
) as f:

    block3 = json.load(f)


expected_noise_hash = (
    block3[
        "noise_sha256"
    ]
)


block3_actions = {}


for record in block3[
    "records"
]:

    key = (
        int(
            record[
                "state_id"
            ]
        ),
        record[
            "condition_id"
        ],
    )

    block3_actions[
        key
    ] = np.asarray(
        record[
            "action"
        ],
        dtype=np.float32,
    )


block3_comparisons = {}


for state_summary in block3[
    "state_summaries"
]:

    state_id = int(
        state_summary[
            "state_id"
        ]
    )


    for comparison in state_summary[
        "comparisons"
    ]:

        block3_comparisons[
            (
                state_id,
                comparison[
                    "condition_id"
                ],
            )
        ] = comparison


# ============================================================
# Construct surface conditions
# ============================================================

surface_conditions = []


for spec in CONTROL_SPECS:

    factual_value = getattr(
        FACTUAL_REASONING,
        spec[
            "field"
        ],
    )


    reasoning = (
        FACTUAL_REASONING
        .replace_field(
            spec[
                "field"
            ],

            ReasoningValue(
                concept_id=
                    factual_value
                    .concept_id,

                text=
                    spec[
                        "text"
                    ],
            ),
        )
    )


    surface_conditions.append(
        {
            **spec,

            "condition":
                InferenceCondition(
                    condition_id=
                        spec[
                            "condition_id"
                        ],

                    observation_id=
                        OBSERVATION_ID,

                    instruction=
                        INSTRUCTION,

                    reasoning=
                        reasoning,

                    noise_seed=
                        NOISE_SEED,
                ),
        }
    )


# ============================================================
# Model setup
# ============================================================

print("=" * 78)

print(
    "SEPTEMBER 26 — BLOCK 4"
)

print(
    "MULTI-STATE TOKEN-MATCHED "
    "SURFACE CONTROLS"
)

print("=" * 78)


config = (
    PreTrainedConfig.from_pretrained(
        str(
            CHECKPOINT
        ),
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


print(
    "\nLoading pretrained SmolVLA..."
)


start = time.perf_counter()


model = (
    SmolVLAPolicy.from_pretrained(
        str(
            CHECKPOINT
        ),
        config=config,
        local_files_only=True,
        strict=True,
    )
)


model.eval()


model_loading_seconds = (
    time.perf_counter()
    - start
)


print(
    "Model loading seconds:",
    model_loading_seconds,
)


# ============================================================
# Observation / preprocessing
# ============================================================

def load_observation(
    state_id,
):

    path = obs_path(
        state_id
    )


    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        return {
            "agentview":
                data[
                    "agentview_image"
                ].copy(),

            "wrist":
                data[
                    "wrist_image"
                ].copy(),

            "position":
                data[
                    "eef_position"
                ].copy(),

            "quaternion":
                data[
                    "eef_quaternion"
                ].copy(),

            "gripper":
                data[
                    "gripper_qpos"
                ].copy(),
        }


def make_batch(
    observation,
    task_text,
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
        task_text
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
# Verify all selected controls are exactly token matched
# ============================================================

reference_observation = (
    load_observation(
        0
    )
)


factual_batch = (
    make_batch(
        reference_observation,
        FACTUAL_CONDITION
        .model_task_text(),
    )
)


factual_tokens = (
    factual_batch[
        "observation.language.tokens"
    ]
    .detach()
    .cpu()
)


factual_token_count = int(
    factual_batch[
        "observation.language.attention_mask"
    ]
    .sum()
    .item()
)


token_audit_records = []


for item in surface_conditions:

    batch = (
        make_batch(
            reference_observation,
            item[
                "condition"
            ]
            .model_task_text(),
        )
    )


    tokens = (
        batch[
            "observation.language.tokens"
        ]
        .detach()
        .cpu()
    )


    active_count = int(
        batch[
            "observation.language.attention_mask"
        ]
        .sum()
        .item()
    )


    if tokens.shape != factual_tokens.shape:

        raise RuntimeError(
            f"{item['condition_id']}: "
            "token shape mismatch."
        )


    changed = int(
        torch.count_nonzero(
            tokens
            !=
            factual_tokens
        )
        .item()
    )


    if active_count != (
        factual_token_count
    ):

        raise RuntimeError(
            f"{item['condition_id']}: "
            "token-count mismatch."
        )


    if changed != (
        item[
            "expected_changed_tokens"
        ]
    ):

        raise RuntimeError(
            f"{item['condition_id']}: "
            f"expected "
            f"{item['expected_changed_tokens']} "
            f"changed tokens but found "
            f"{changed}."
        )


    token_audit_records.append(
        {
            "condition_id":
                item[
                    "condition_id"
                ],

            "field":
                item[
                    "field"
                ],

            "surface_text":
                item[
                    "text"
                ],

            "active_token_count":
                active_count,

            "changed_token_count":
                changed,

            "semantic_hash_matches_factual":
                bool(
                    item[
                        "condition"
                    ]
                    .reasoning
                    .semantic_hash()
                    ==
                    FACTUAL_REASONING
                    .semantic_hash()
                ),
        }
    )


print(
    "\nSelected-control token audit: PASS"
)

print(
    "Factual active tokens:",
    factual_token_count,
)


# ============================================================
# Recreate Block-3 fixed noise
# ============================================================

state_tensor = (
    factual_batch[
        "observation.state"
    ]
)


noise_shape = (
    state_tensor.shape[
        0
    ],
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
    sha256_array(
        noise_array
    )
)


print(
    "Noise SHA256:",
    noise_sha256,
)


if noise_sha256 != (
    expected_noise_hash
):

    raise RuntimeError(
        "Noise hash does not match Block 3."
    )


# ============================================================
# Inference helper
# ============================================================

def infer_action(
    batch,
):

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


    action = (
        postprocessor(
            normalized.float()
        )
        .detach()
        .cpu()
        .float()
        .numpy()
        .reshape(-1)
    )


    return (
        action,
        elapsed,
    )


# ============================================================
# Multi-state experiment
# ============================================================

state_results = []

all_surface_values = []

all_inference_times = []

cross_run_factual_passes = 0

within_run_repeat_passes = 0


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


    factual_batch = (
        make_batch(
            observation,
            FACTUAL_CONDITION
            .model_task_text(),
        )
    )


    factual_action, elapsed = (
        infer_action(
            factual_batch
        )
    )


    all_inference_times.append(
        elapsed
    )


    old_factual = (
        block3_actions[
            (
                state_id,
                "factual_reasoning",
            )
        ]
    )


    cross_run_exact = bool(
        np.array_equal(
            factual_action,
            old_factual,
        )
    )


    cross_run_l2 = float(
        np.linalg.norm(
            factual_action.astype(
                np.float64
            )
            -
            old_factual.astype(
                np.float64
            )
        )
    )


    if cross_run_exact:

        cross_run_factual_passes += 1


    print(
        "Cross-run factual exact:",
        cross_run_exact,
    )

    print(
        "Cross-run factual L2:",
        cross_run_l2,
    )


    control_results = []


    for item in surface_conditions:

        batch = (
            make_batch(
                observation,
                item[
                    "condition"
                ]
                .model_task_text(),
            )
        )


        action, elapsed = (
            infer_action(
                batch
            )
        )


        all_inference_times.append(
            elapsed
        )


        metrics = (
            action_metrics(
                factual_action,
                action,
            )
        )


        all_surface_values.append(
            metrics[
                "action_l2"
            ]
        )


        result = {
            "condition_id":
                item[
                    "condition_id"
                ],

            "field":
                item[
                    "field"
                ],

            "surface_text":
                item[
                    "text"
                ],

            "action":
                action.tolist(),

            "inference_seconds":
                elapsed,

            **metrics,
        }


        control_results.append(
            result
        )


        print(
            "\nControl:",
            item[
                "condition_id"
            ],
        )

        print(
            "  action L2:",
            metrics[
                "action_l2"
            ],
        )

        print(
            "  translation L2:",
            metrics[
                "translation_l2"
            ],
        )

        print(
            "  gripper diff:",
            metrics[
                "gripper_abs_difference"
            ],
        )


    # Exact within-run repeat
    repeat_action, elapsed = (
        infer_action(
            factual_batch
        )
    )


    all_inference_times.append(
        elapsed
    )


    repeat_exact = bool(
        np.array_equal(
            factual_action,
            repeat_action,
        )
    )


    repeat_l2 = float(
        np.linalg.norm(
            factual_action.astype(
                np.float64
            )
            -
            repeat_action.astype(
                np.float64
            )
        )
    )


    if repeat_exact:

        within_run_repeat_passes += 1


    surface_values = np.asarray(
        [
            result[
                "action_l2"
            ]
            for result
            in control_results
        ],
        dtype=np.float64,
    )


    block3_state = next(
        summary

        for summary in block3[
            "state_summaries"
        ]

        if int(
            summary[
                "state_id"
            ]
        )
        ==
        state_id
    )


    semantic_mean = float(
        block3_state[
            "semantic_action_l2_mean"
        ]
    )


    surface_mean = float(
        surface_values.mean()
    )


    # Field-matched diagnostics
    u_surface = next(
        result[
            "action_l2"
        ]

        for result in control_results

        if result[
            "condition_id"
        ]
        ==
        "surface_u_advance_gripper_open"
    )


    g_surface_values = np.asarray(
        [
            result[
                "action_l2"
            ]

            for result
            in control_results

            if result[
                "field"
            ]
            ==
            "g_t"
        ],
        dtype=np.float64,
    )


    semantic_action_reverse = float(
        block3_comparisons[
            (
                state_id,
                "action_intention_reversal",
            )
        ][
            "action_l2"
        ]
    )


    semantic_gripper_change = float(
        block3_comparisons[
            (
                state_id,
                "gripper_intention_change",
            )
        ][
            "action_l2"
        ]
    )


    semantic_expected_change = float(
        block3_comparisons[
            (
                state_id,
                "expected_state_change",
            )
        ][
            "action_l2"
        ]
    )


    state_result = {
        "state_id":
            state_id,

        "cross_run_factual_exact":
            cross_run_exact,

        "cross_run_factual_l2":
            cross_run_l2,

        "within_run_factual_repeat_exact":
            repeat_exact,

        "within_run_factual_repeat_l2":
            repeat_l2,

        "surface_controls":
            control_results,

        "surface_action_l2_mean":
            surface_mean,

        "surface_action_l2_std":
            float(
                surface_values.std(
                    ddof=0
                )
            ),

        "block3_semantic_action_l2_mean":
            semantic_mean,

        "semantic_mean_minus_surface_mean":
            float(
                semantic_mean
                -
                surface_mean
            ),

        "field_matched": {
            "u_surface_action_l2":
                float(
                    u_surface
                ),

            "semantic_action_intention_l2":
                semantic_action_reverse,

            "action_intention_minus_u_surface":
                float(
                    semantic_action_reverse
                    -
                    u_surface
                ),

            "semantic_gripper_intention_l2":
                semantic_gripper_change,

            "gripper_intention_minus_u_surface":
                float(
                    semantic_gripper_change
                    -
                    u_surface
                ),

            "g_surface_mean_action_l2":
                float(
                    g_surface_values.mean()
                ),

            "semantic_expected_state_l2":
                semantic_expected_change,

            "expected_state_minus_g_surface_mean":
                float(
                    semantic_expected_change
                    -
                    g_surface_values.mean()
                ),
        },
    }


    state_results.append(
        state_result
    )


    print(
        "\nSTATE SUMMARY"
    )

    print(
        "Surface-control mean L2:",
        surface_mean,
    )

    print(
        "Block-3 semantic mean L2:",
        semantic_mean,
    )

    print(
        "Semantic mean - surface mean:",
        semantic_mean
        -
        surface_mean,
    )

    print(
        "Factual repeat exact:",
        repeat_exact,
    )


# ============================================================
# Candidate aggregation
# ============================================================

candidate_summaries = {}


for spec in CONTROL_SPECS:

    values = np.asarray(
        [
            result[
                "action_l2"
            ]

            for state in state_results

            for result in state[
                "surface_controls"
            ]

            if result[
                "condition_id"
            ]
            ==
            spec[
                "condition_id"
            ]
        ],
        dtype=np.float64,
    )


    candidate_summaries[
        spec[
            "condition_id"
        ]
    ] = {
        "field":
            spec[
                "field"
            ],

        "surface_text":
            spec[
                "text"
            ],

        "num_states":
            len(
                values
            ),

        "action_l2_mean":
            float(
                values.mean()
            ),

        "action_l2_std":
            float(
                values.std(
                    ddof=0
                )
            ),

        "action_l2_min":
            float(
                values.min()
            ),

        "action_l2_max":
            float(
                values.max()
            ),
    }


# ============================================================
# Aggregate
# ============================================================

all_surface_values = np.asarray(
    all_surface_values,
    dtype=np.float64,
)


state_surface_means = np.asarray(
    [
        state[
            "surface_action_l2_mean"
        ]

        for state in state_results
    ],
    dtype=np.float64,
)


state_semantic_means = np.asarray(
    [
        state[
            "block3_semantic_action_l2_mean"
        ]

        for state in state_results
    ],
    dtype=np.float64,
)


inference_times = np.asarray(
    all_inference_times,
    dtype=np.float64,
)


aggregate = {
    "num_states":
        5,

    "num_surface_controls":
        len(
            CONTROL_SPECS
        ),

    "surface_control_state_pairs":
        int(
            len(
                all_surface_values
            )
        ),

    "total_new_model_inferences":
        int(
            len(
                all_inference_times
            )
        ),

    "cross_run_factual_exact_passes":
        cross_run_factual_passes,

    "within_run_repeat_exact_passes":
        within_run_repeat_passes,

    "surface_action_l2_global_mean":
        float(
            all_surface_values.mean()
        ),

    "surface_action_l2_global_std":
        float(
            all_surface_values.std(
                ddof=0
            )
        ),

    "state_surface_mean_action_l2_mean":
        float(
            state_surface_means.mean()
        ),

    "block3_semantic_action_l2_global_mean":
        float(
            block3[
                "aggregate"
            ][
                "semantic_action_l2_global_mean"
            ]
        ),

    "semantic_mean_minus_surface_mean":
        float(
            state_semantic_means.mean()
            -
            state_surface_means.mean()
        ),

    "states_semantic_mean_above_surface_mean":
        int(
            np.sum(
                state_semantic_means
                >
                state_surface_means
            )
        ),

    "states_semantic_mean_below_surface_mean":
        int(
            np.sum(
                state_semantic_means
                <
                state_surface_means
            )
        ),

    "mean_inference_seconds":
        float(
            inference_times.mean()
        ),

    "noise_seed":
        NOISE_SEED,

    "noise_sha256":
        noise_sha256,
}


# ============================================================
# Save
# ============================================================

report = {
    "calendar_date":
        "2026-09-26",

    "block":
        4,

    "stage":
        2,

    "experiment":
        (
            "multi-state same-length localized-token "
            "surface-control inference"
        ),

    "control_selection":
        CONTROL_SPECS,

    "token_audit":
        token_audit_records,

    "state_results":
        state_results,

    "candidate_summaries":
        candidate_summaries,

    "aggregate":
        aggregate,

    "simulator_actions":
        0,

    "interpretation_scope":
        (
            "The surface controls preserve the experimenter's "
            "semantic concept IDs and total model token count "
            "while changing one or two localized language "
            "tokens. This reduces token-length and downstream "
            "position-shift confounds but does not prove perfect "
            "natural-language semantic equivalence."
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
# Print final summary
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "TOKEN-MATCHED SURFACE CONTROL SUMMARY"
)

print("=" * 78)


print(
    "New model inferences:",
    aggregate[
        "total_new_model_inferences"
    ],
)


print(
    "Cross-run factual exact:",
    aggregate[
        "cross_run_factual_exact_passes"
    ],
    "/ 5",
)


print(
    "Within-run factual repeats exact:",
    aggregate[
        "within_run_repeat_exact_passes"
    ],
    "/ 5",
)


print(
    "\nMatched surface-control "
    "global action L2 mean:",
    aggregate[
        "surface_action_l2_global_mean"
    ],
)


print(
    "Matched surface-control "
    "global action L2 std:",
    aggregate[
        "surface_action_l2_global_std"
    ],
)


print(
    "Block-3 semantic intervention "
    "global action L2 mean:",
    aggregate[
        "block3_semantic_action_l2_global_mean"
    ],
)


print(
    "Semantic mean - matched "
    "surface mean:",
    aggregate[
        "semantic_mean_minus_surface_mean"
    ],
)


print(
    "States semantic mean > "
    "matched surface mean:",
    aggregate[
        "states_semantic_mean_above_surface_mean"
    ],
)


print(
    "States semantic mean < "
    "matched surface mean:",
    aggregate[
        "states_semantic_mean_below_surface_mean"
    ],
)


print(
    "\nCANDIDATE SUMMARIES"
)


for condition_id, summary in (
    candidate_summaries.items()
):

    print(
        "\n",
        condition_id,
    )

    print(
        "  field:",
        summary[
            "field"
        ],
    )

    print(
        "  mean action L2:",
        summary[
            "action_l2_mean"
        ],
    )

    print(
        "  std:",
        summary[
            "action_l2_std"
        ],
    )


print(
    "\nReport:",
    REPORT_PATH,
)


if (
    aggregate[
        "cross_run_factual_exact_passes"
    ]
    ==
    5
    and
    aggregate[
        "within_run_repeat_exact_passes"
    ]
    ==
    5
    and
    aggregate[
        "total_new_model_inferences"
    ]
    ==
    35
):

    print(
        "\nTOKEN-MATCHED SURFACE "
        "CONTROL EXPERIMENT: PASS"
    )

else:

    print(
        "\nTOKEN-MATCHED SURFACE "
        "CONTROL EXPERIMENT: "
        "REQUIRES INVESTIGATION"
    )
