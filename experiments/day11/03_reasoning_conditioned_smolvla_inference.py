"""
September 26 — Block 2, Stage 2

First genuine reasoning-conditioned SmolVLA sensitivity experiment.

All comparisons use:
- identical archived LIBERO observation;
- identical original task instruction;
- identical explicit flow-matching noise tensor.

Only the reasoning-conditioned model text changes.

This is a prompt-conditioning sensitivity diagnostic.
It is not yet a learned separate reasoning-adapter result.
"""

import csv
import hashlib
import json
import time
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

OBSERVATION_PATH = (
    PROJECT
    / "outputs/day10/multistate_observations/"
      "task_00_state_00.npz"
)

PREFLIGHT_PATH = (
    PROJECT
    / "outputs/day11/"
      "reasoning_interface_preflight_v2.json"
)

TOKEN_AUDIT_PATH = (
    PROJECT
    / "outputs/day11/"
      "reasoning_tokenization_audit_v2.json"
)

OUTPUT = (
    PROJECT
    / "outputs/day11"
)

REPORT_PATH = (
    OUTPUT
    / "reasoning_conditioned_smolvla_inference.json"
)

CSV_PATH = (
    OUTPUT
    / "reasoning_conditioned_smolvla_inference.csv"
)


NOISE_SEED = 20260924

torch.set_num_threads(4)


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
# Load validated compact conditions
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
        "Tokenization audit did not pass."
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


# Exact factual repeat at end.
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
# Load archived observation
# ============================================================

with np.load(
    OBSERVATION_PATH,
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


observation_hashes = {
    "agentview_sha256":
        sha256_array(
            agentview
        ),

    "wrist_sha256":
        sha256_array(
            wrist
        ),
}


# ============================================================
# Configure SmolVLA
# ============================================================

print("=" * 78)

print(
    "SEPTEMBER 26 — BLOCK 2"
)

print(
    "REASONING-CONDITIONED SMOLVLA "
    "SENSITIVITY EXPERIMENT"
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
# Preprocess condition
# ============================================================

def make_batch(
    model_task_text,
):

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
        model_task_text
    ]


    observation = (
        env_preprocessor(
            observation
        )
    )


    return preprocessor(
        observation
    )


# ============================================================
# Create ONE exact fixed noise tensor
# ============================================================

reference_batch = (
    make_batch(
        factual_metadata[
            "model_task_text"
        ]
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
    "Noise shape:",
    noise_shape,
)

print(
    "Noise SHA256:",
    noise_sha256,
)


# ============================================================
# Run all conditions
# ============================================================

records = []

actions = {}


for condition in conditions:

    condition_id = (
        condition[
            "condition_id"
        ]
    )


    print(
        "\n" + "-" * 78
    )

    print(
        "Condition:",
        condition_id,
    )

    print(
        "Kind:",
        condition[
            "kind"
        ],
    )


    batch = (
        make_batch(
            condition[
                "model_task_text"
            ]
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


    token_hash = (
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


    inference_start = (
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


    inference_seconds = (
        time.perf_counter()
        - inference_start
    )


    normalized = (
        normalized.float()
    )


    postprocessed = (
        postprocessor(
            normalized
        )
    )


    action = (
        postprocessed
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
            f"Unexpected action shape: "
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


    actions[
        condition_id
    ] = action


    print(
        "Active tokens:",
        active_tokens,
    )

    print(
        "Token SHA256:",
        token_hash,
    )

    print(
        "Action:",
        action.tolist(),
    )

    print(
        "Inference seconds:",
        inference_seconds,
    )


    records.append(
        {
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

            "model_task_text":
                condition[
                    "model_task_text"
                ],

            "active_token_count":
                active_tokens,

            "token_sha256":
                token_hash,

            "noise_seed":
                NOISE_SEED,

            "noise_sha256":
                noise_sha256,

            "normalized_action":
                normalized_array.tolist(),

            "action":
                action.tolist(),

            "inference_seconds":
                inference_seconds,
        }
    )


# ============================================================
# Factual repeat check
# ============================================================

factual_action = (
    actions[
        "factual_reasoning"
    ]
)


repeat_action = (
    actions[
        "factual_reasoning_repeat"
    ]
)


factual_repeat_exact = bool(
    np.array_equal(
        factual_action,
        repeat_action,
    )
)


factual_repeat_allclose = bool(
    np.allclose(
        factual_action,
        repeat_action,
        atol=1e-7,
        rtol=0.0,
    )
)


repeat_metrics = (
    action_metrics(
        factual_action,
        repeat_action,
    )
)


# ============================================================
# Compare conditions to factual
# ============================================================

comparison_records = []


for record in records:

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
            factual_action,
            actions[
                condition_id
            ],
        )
    )


    comparison = {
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


    comparison_records.append(
        comparison
    )


# ============================================================
# Extract paraphrase and semantic metrics
# ============================================================

semantic_comparisons = [
    record

    for record in comparison_records

    if record[
        "kind"
    ]
    ==
    "semantic"
]


paraphrase_comparison = next(
    record

    for record in comparison_records

    if record[
        "kind"
    ]
    ==
    "paraphrase_control"
)


instruction_only_comparison = next(
    record

    for record in comparison_records

    if record[
        "condition_id"
    ]
    ==
    "instruction_only"
)


semantic_action_l2 = np.asarray(
    [
        record[
            "action_l2"
        ]

        for record
        in semantic_comparisons
    ],
    dtype=np.float64,
)


semantic_translation_l2 = (
    np.asarray(
        [
            record[
                "translation_l2"
            ]

            for record
            in semantic_comparisons
        ],
        dtype=np.float64,
    )
)


semantic_gripper_diff = (
    np.asarray(
        [
            record[
                "gripper_abs_difference"
            ]

            for record
            in semantic_comparisons
        ],
        dtype=np.float64,
    )
)


paraphrase_action_l2 = float(
    paraphrase_comparison[
        "action_l2"
    ]
)


# ============================================================
# Control-margin diagnostics
# ============================================================

for comparison in semantic_comparisons:

    comparison[
        "action_l2_minus_paraphrase"
    ] = float(
        comparison[
            "action_l2"
        ]
        -
        paraphrase_action_l2
    )


# ============================================================
# Aggregate
# ============================================================

inference_times = np.asarray(
    [
        record[
            "inference_seconds"
        ]

        for record
        in records
    ],
    dtype=np.float64,
)


aggregate = {
    "num_model_inferences":
        len(
            records
        ),

    "num_semantic_interventions":
        len(
            semantic_comparisons
        ),

    "num_paraphrase_controls":
        1,

    "noise_seed":
        NOISE_SEED,

    "noise_sha256":
        noise_sha256,

    "factual_repeat_exact":
        factual_repeat_exact,

    "factual_repeat_allclose_atol_1e7":
        factual_repeat_allclose,

    "factual_repeat_action_l2":
        repeat_metrics[
            "action_l2"
        ],

    "instruction_only_vs_factual_action_l2":
        float(
            instruction_only_comparison[
                "action_l2"
            ]
        ),

    "semantic_action_l2_mean":
        float(
            semantic_action_l2.mean()
        ),

    "semantic_action_l2_std":
        float(
            semantic_action_l2.std(
                ddof=0
            )
        ),

    "semantic_action_l2_min":
        float(
            semantic_action_l2.min()
        ),

    "semantic_action_l2_max":
        float(
            semantic_action_l2.max()
        ),

    "semantic_translation_l2_mean":
        float(
            semantic_translation_l2.mean()
        ),

    "semantic_gripper_abs_difference_mean":
        float(
            semantic_gripper_diff.mean()
        ),

    "paraphrase_action_l2":
        paraphrase_action_l2,

    "semantic_mean_minus_paraphrase":
        float(
            semantic_action_l2.mean()
            -
            paraphrase_action_l2
        ),

    "inference_seconds_mean":
        float(
            inference_times.mean()
        ),

    "inference_seconds_std":
        float(
            inference_times.std(
                ddof=0
            )
        ),
}


# ============================================================
# Print comparisons
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "REASONING-CONDITIONED ACTION "
    "SENSITIVITY SUMMARY"
)

print("=" * 78)


print(
    "Factual repeat exact:",
    aggregate[
        "factual_repeat_exact"
    ],
)


print(
    "Factual repeat action L2:",
    aggregate[
        "factual_repeat_action_l2"
    ],
)


print(
    "\nInstruction-only vs factual "
    "action L2:",
    aggregate[
        "instruction_only_vs_factual_action_l2"
    ],
)


for comparison in comparison_records:

    print(
        "\nCondition:",
        comparison[
            "condition_id"
        ],
    )

    print(
        "  action L2:",
        comparison[
            "action_l2"
        ],
    )

    print(
        "  translation L2:",
        comparison[
            "translation_l2"
        ],
    )

    print(
        "  rotation L2:",
        comparison[
            "rotation_l2"
        ],
    )

    print(
        "  gripper abs diff:",
        comparison[
            "gripper_abs_difference"
        ],
    )


    if (
        comparison[
            "kind"
        ]
        ==
        "semantic"
    ):

        print(
            "  action L2 - paraphrase:",
            comparison[
                "action_l2_minus_paraphrase"
            ],
        )


print(
    "\nSemantic action L2 mean:",
    aggregate[
        "semantic_action_l2_mean"
    ],
)


print(
    "Semantic action L2 std:",
    aggregate[
        "semantic_action_l2_std"
    ],
)


print(
    "Paraphrase action L2:",
    aggregate[
        "paraphrase_action_l2"
    ],
)


print(
    "Semantic mean - paraphrase:",
    aggregate[
        "semantic_mean_minus_paraphrase"
    ],
)


print(
    "Mean inference seconds:",
    aggregate[
        "inference_seconds_mean"
    ],
)


# ============================================================
# Save JSON
# ============================================================

report = {
    "calendar_date":
        "2026-09-26",

    "block":
        2,

    "stage":
        2,

    "experiment_type":
        (
            "reasoning-conditioned prompt "
            "sensitivity diagnostic"
        ),

    "observation_file":
        str(
            OBSERVATION_PATH
        ),

    "observation_hashes":
        observation_hashes,

    "preflight_file":
        str(
            PREFLIGHT_PATH
        ),

    "tokenization_audit_file":
        str(
            TOKEN_AUDIT_PATH
        ),

    "model_loading_seconds":
        model_loading_seconds,

    "records":
        records,

    "comparisons_to_factual":
        comparison_records,

    "factual_repeat_metrics":
        repeat_metrics,

    "aggregate":
        aggregate,

    "simulator_actions_executed":
        0,

    "causal_reasoning_claim":
        False,

    "interpretation_scope":
        (
            "This experiment measures learned action "
            "sensitivity to compact reasoning-conditioned "
            "prompt interventions under identical archived "
            "observation and identical explicit flow-matching "
            "noise. The reasoning state is serialized into "
            "the model text; this is not yet a separate "
            "learned reasoning adapter or proof of causal "
            "reasoning faithfulness."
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
        f,
        lineterminator="\n",
    )


    writer.writerow(
        [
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


    for comparison in comparison_records:

        writer.writerow(
            [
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


print(
    "\nJSON report:",
    REPORT_PATH,
)

print(
    "CSV report:",
    CSV_PATH,
)


if (
    factual_repeat_allclose
    and
    token_audit[
        "aggregate"
    ][
        "all_reasoning_interventions_visible_in_token_sequence"
    ]
):

    print(
        "\nREASONING-CONDITIONED "
        "SMOLVLA INFERENCE: PASS"
    )

else:

    print(
        "\nREASONING-CONDITIONED "
        "SMOLVLA INFERENCE: "
        "REQUIRES INVESTIGATION"
    )
