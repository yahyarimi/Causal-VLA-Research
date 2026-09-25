"""
September 26 — Block 2, Stage 1

Reasoning-conditioned SmolVLA tokenization audit.

Purpose
-------
Before running learned inference, verify that every validated
reasoning intervention actually survives the SmolVLA preprocessing
pipeline and produces a distinct language-token representation.

No model weights are loaded.
No action is generated.
No simulator is launched.
"""

import hashlib
import json
import sys

from pathlib import Path

import numpy as np
import torch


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

OUTPUT = (
    PROJECT
    / "outputs/day11"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_PATH = (
    OUTPUT
    / "reasoning_tokenization_audit_v2.json"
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


# ============================================================
# Helpers
# ============================================================

def sha256_array(
    value,
):

    array = (
        value
        .detach()
        .cpu()
        .contiguous()
        .numpy()
    )

    return hashlib.sha256(
        array.tobytes()
    ).hexdigest()


def tensor_summary(
    value,
):

    return {
        "shape":
            list(
                value.shape
            ),

        "dtype":
            str(
                value.dtype
            ),

        "sha256":
            sha256_array(
                value
            ),
    }


# ============================================================
# Load validated Block-1 conditions
# ============================================================

with open(
    PREFLIGHT_PATH,
    "r",
    encoding="utf-8",
) as f:

    preflight = json.load(f)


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


# ============================================================
# SmolVLA preprocessing configuration
# ============================================================

config = (
    PreTrainedConfig.from_pretrained(
        str(
            CHECKPOINT
        ),
        local_files_only=True,
    )
)


config.device = "cpu"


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


preprocessor, _ = (
    make_pre_post_processors(
        config,
        pretrained_path=str(
            RUNTIME
        ),
    )
)


# ============================================================
# Preprocess one language condition
# ============================================================

def preprocess_condition(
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


    batch = (
        preprocessor(
            observation
        )
    )


    return batch


# ============================================================
# Inspect first batch and locate token tensors
# ============================================================

reference_batch = (
    preprocess_condition(
        conditions[0][
            "model_task_text"
        ]
    )
)


print("=" * 78)

print(
    "SEPTEMBER 26 — BLOCK 2"
)

print(
    "SMOLVLA COMPACT REASONING TOKENIZATION AUDIT — V2"
)

print("=" * 78)


print(
    "\nPreprocessor batch keys:"
)


for key, value in reference_batch.items():

    if torch.is_tensor(
        value
    ):

        print(
            f"  {key}: "
            f"shape={tuple(value.shape)}, "
            f"dtype={value.dtype}"
        )

    else:

        print(
            f"  {key}: "
            f"type={type(value).__name__}"
        )


token_candidates = [
    key

    for key, value
    in reference_batch.items()

    if (
        torch.is_tensor(
            value
        )
        and
        "token"
        in key.lower()
    )
]


mask_candidates = [
    key

    for key, value
    in reference_batch.items()

    if (
        torch.is_tensor(
            value
        )
        and
        "mask"
        in key.lower()
        and
        (
            "language"
            in key.lower()
            or
            "attention"
            in key.lower()
        )
    )
]


if len(
    token_candidates
) != 1:

    raise RuntimeError(
        "Could not uniquely identify language "
        "token tensor. Candidates: "
        f"{token_candidates}"
    )


TOKEN_KEY = (
    token_candidates[
        0
    ]
)


if len(
    mask_candidates
) > 1:

    raise RuntimeError(
        "Multiple candidate language masks: "
        f"{mask_candidates}"
    )


MASK_KEY = (
    mask_candidates[
        0
    ]
    if mask_candidates
    else None
)


print(
    "\nDetected token key:",
    TOKEN_KEY,
)


print(
    "Detected mask key:",
    MASK_KEY,
)


# ============================================================
# Process all conditions
# ============================================================

records = []

token_arrays = {}


for condition in conditions:

    batch = (
        preprocess_condition(
            condition[
                "model_task_text"
            ]
        )
    )


    tokens = (
        batch[
            TOKEN_KEY
        ]
        .detach()
        .cpu()
    )


    token_arrays[
        condition[
            "condition_id"
        ]
    ] = tokens.clone()


    if MASK_KEY is not None:

        mask = (
            batch[
                MASK_KEY
            ]
            .detach()
            .cpu()
        )


        active_token_count = int(
            mask
            .to(
                dtype=torch.int64
            )
            .sum()
            .item()
        )


        mask_summary = (
            tensor_summary(
                mask
            )
        )

    else:

        active_token_count = None

        mask_summary = None


    record = {
        "condition_id":
            condition[
                "condition_id"
            ],

        "kind":
            condition[
                "kind"
            ],

        "field":
            condition[
                "field"
            ],

        "character_count":
            len(
                condition[
                    "model_task_text"
                ]
            ),

        "token_tensor":
            tensor_summary(
                tokens
            ),

        "active_token_count":
            active_token_count,

        "mask_tensor":
            mask_summary,
    }


    records.append(
        record
    )


    print(
        "\n" + "-" * 78
    )

    print(
        "Condition:",
        record[
            "condition_id"
        ],
    )

    print(
        "Kind:",
        record[
            "kind"
        ],
    )

    print(
        "Text characters:",
        record[
            "character_count"
        ],
    )

    print(
        "Token shape:",
        record[
            "token_tensor"
        ][
            "shape"
        ],
    )

    print(
        "Token SHA256:",
        record[
            "token_tensor"
        ][
            "sha256"
        ],
    )

    print(
        "Active token count:",
        active_token_count,
    )


# ============================================================
# Compare every condition to factual reasoning
# ============================================================

factual_tokens = (
    token_arrays[
        "factual_reasoning"
    ]
)


comparison_records = []


for condition in conditions:

    condition_id = (
        condition[
            "condition_id"
        ]
    )


    if condition_id == (
        "factual_reasoning"
    ):

        continue


    candidate_tokens = (
        token_arrays[
            condition_id
        ]
    )


    same_shape = (
        factual_tokens.shape
        ==
        candidate_tokens.shape
    )


    if same_shape:

        token_equal = (
            factual_tokens
            ==
            candidate_tokens
        )


        exact_equal = bool(
            torch.equal(
                factual_tokens,
                candidate_tokens,
            )
        )


        changed_positions = (
            torch.nonzero(
                ~token_equal,
                as_tuple=False,
            )
        )


        changed_token_count = int(
            changed_positions.shape[
                0
            ]
        )


        if changed_token_count > 0:

            flattened_positions = (
                changed_positions[
                    :,
                    -1
                ]
                .tolist()
            )


            first_changed_position = int(
                min(
                    flattened_positions
                )
            )


            last_changed_position = int(
                max(
                    flattened_positions
                )
            )

        else:

            first_changed_position = None

            last_changed_position = None


    else:

        exact_equal = False

        changed_token_count = None

        first_changed_position = None

        last_changed_position = None


    comparison = {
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

        "same_shape_as_factual":
            same_shape,

        "token_sequence_exactly_equal_to_factual":
            exact_equal,

        "changed_token_count":
            changed_token_count,

        "first_changed_token_position":
            first_changed_position,

        "last_changed_token_position":
            last_changed_position,
    }


    comparison_records.append(
        comparison
    )


    print(
        "\nComparison to factual:"
    )

    print(
        json.dumps(
            comparison,
            indent=2,
        )
    )


# ============================================================
# Intervention visibility checks
# ============================================================

intervention_comparisons = [
    record

    for record
    in comparison_records

    if record[
        "condition_id"
    ]
    != "instruction_only"
]


all_interventions_visible = all(

    not record[
        "token_sequence_exactly_equal_to_factual"
    ]

    for record
    in intervention_comparisons
)


if not all_interventions_visible:

    invisible = [
        record[
            "condition_id"
        ]

        for record
        in intervention_comparisons

        if record[
            "token_sequence_exactly_equal_to_factual"
        ]
    ]


    print(
        "\nWARNING: intervention text was "
        "not visible after tokenization:"
    )

    print(
        invisible
    )


# ============================================================
# Determinism check
# ============================================================

factual_repeat_batch = (
    preprocess_condition(
        factual_metadata[
            "model_task_text"
        ]
    )
)


factual_repeat_tokens = (
    factual_repeat_batch[
        TOKEN_KEY
    ]
    .detach()
    .cpu()
)


tokenization_deterministic = bool(
    torch.equal(
        factual_tokens,
        factual_repeat_tokens,
    )
)


# ============================================================
# Aggregate
# ============================================================

aggregate = {
    "num_conditions":
        len(
            conditions
        ),

    "num_reasoning_interventions":
        len(
            intervention_comparisons
        ),

    "token_key":
        TOKEN_KEY,

    "mask_key":
        MASK_KEY,

    "tokenization_deterministic":
        tokenization_deterministic,

    "all_reasoning_interventions_visible_in_token_sequence":
        bool(
            all_interventions_visible
        ),

    "model_weights_loaded":
        False,

    "model_inferences":
        0,

    "simulator_actions":
        0,
}


report = {
    "calendar_date":
        "2026-09-26",

    "block":
        2,

    "stage":
        1,

    "observation_file":
        str(
            OBSERVATION_PATH
        ),

    "preflight_file":
        str(
            PREFLIGHT_PATH
        ),

    "records":
        records,

    "comparisons_to_factual":
        comparison_records,

    "aggregate":
        aggregate,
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
    "\n" + "=" * 78
)

print(
    "TOKENIZATION AUDIT SUMMARY"
)

print("=" * 78)


print(
    "Conditions:",
    aggregate[
        "num_conditions"
    ],
)


print(
    "Reasoning interventions:",
    aggregate[
        "num_reasoning_interventions"
    ],
)


print(
    "Tokenization deterministic:",
    aggregate[
        "tokenization_deterministic"
    ],
)


print(
    "All interventions visible "
    "after tokenization:",
    aggregate[
        "all_reasoning_interventions_visible_in_token_sequence"
    ],
)


print(
    "\nReport:",
    REPORT_PATH,
)


if (
    aggregate[
        "tokenization_deterministic"
    ]
    and
    aggregate[
        "all_reasoning_interventions_visible_in_token_sequence"
    ]
):

    print(
        "\nREASONING TOKENIZATION AUDIT: PASS"
    )

else:

    print(
        "\nREASONING TOKENIZATION AUDIT: "
        "REQUIRES REDESIGN"
    )
