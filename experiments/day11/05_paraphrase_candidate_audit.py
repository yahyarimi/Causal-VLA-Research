"""
September 26 — Block 4, Stage 1

Paraphrase candidate and token-alignment audit.

Purpose
-------
Find semantics-preserving q_t surface variants that:

1. preserve the factual semantic concept ID;
2. survive SmolVLA preprocessing;
3. preferably match the factual total token length;
4. preferably alter only a small localized region of the
   language-token sequence.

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

PROJECT = HOME / "msc_thesis/project"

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
    / "paraphrase_candidate_audit.json"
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


# ============================================================
# Candidate surface forms
# ============================================================

# All candidates retain the SAME semantic concept ID
# as factual q_t:
#
# subtask.locate_and_approach_target

CANDIDATE_TEXTS = [
    "move closer",
    "advance",
    "draw near",
    "move nearer",
    "come closer",
    "get closer",
    "approach it",
    "move toward",
    "go closer",
    "near target",
    "approach target",
]


# ============================================================
# Helpers
# ============================================================

def sha256_tensor(
    tensor,
):

    array = (
        tensor
        .detach()
        .cpu()
        .contiguous()
        .numpy()
    )

    return hashlib.sha256(
        array.tobytes()
    ).hexdigest()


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
# SmolVLA preprocessors
# ============================================================

config = (
    PreTrainedConfig.from_pretrained(
        str(CHECKPOINT),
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


def make_batch(
    task_text,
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
        task_text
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
# Factual reference
# ============================================================

factual_text = (
    FACTUAL_CONDITION.model_task_text()
)


factual_batch = (
    make_batch(
        factual_text
    )
)


factual_tokens = (
    factual_batch[
        "observation.language.tokens"
    ]
    .detach()
    .cpu()
)


factual_mask = (
    factual_batch[
        "observation.language.attention_mask"
    ]
    .detach()
    .cpu()
)


factual_active_tokens = int(
    factual_mask
    .to(
        dtype=torch.int64
    )
    .sum()
    .item()
)


print("=" * 78)

print(
    "SEPTEMBER 26 — BLOCK 4"
)

print(
    "PARAPHRASE CANDIDATE / "
    "TOKEN-ALIGNMENT AUDIT"
)

print("=" * 78)


print(
    "\nFactual q_t surface:",
    FACTUAL_REASONING.q_t.text,
)

print(
    "Factual semantic ID:",
    FACTUAL_REASONING.q_t.concept_id,
)

print(
    "Factual active tokens:",
    factual_active_tokens,
)

print(
    "Factual token SHA256:",
    sha256_tensor(
        factual_tokens
    ),
)


# ============================================================
# Audit candidates
# ============================================================

records = []


for candidate_text in CANDIDATE_TEXTS:

    candidate_reasoning = (
        FACTUAL_REASONING.replace_field(
            "q_t",

            ReasoningValue(
                concept_id=
                    FACTUAL_REASONING
                    .q_t
                    .concept_id,

                text=
                    candidate_text,
            ),
        )
    )


    condition = InferenceCondition(

        condition_id=(
            "paraphrase_"
            + candidate_text
            .replace(
                " ",
                "_",
            )
        ),

        observation_id=
            OBSERVATION_ID,

        instruction=
            INSTRUCTION,

        reasoning=
            candidate_reasoning,

        noise_seed=
            NOISE_SEED,
    )


    candidate_batch = (
        make_batch(
            condition.model_task_text()
        )
    )


    candidate_tokens = (
        candidate_batch[
            "observation.language.tokens"
        ]
        .detach()
        .cpu()
    )


    candidate_mask = (
        candidate_batch[
            "observation.language.attention_mask"
        ]
        .detach()
        .cpu()
    )


    active_tokens = int(
        candidate_mask
        .to(
            dtype=torch.int64
        )
        .sum()
        .item()
    )


    same_shape = (
        factual_tokens.shape
        ==
        candidate_tokens.shape
    )


    if same_shape:

        equality = (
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
                ~equality,
                as_tuple=False,
            )
        )


        changed_count = int(
            changed_positions.shape[
                0
            ]
        )


        if changed_count > 0:

            sequence_positions = (
                changed_positions[
                    :,
                    -1
                ]
                .tolist()
            )


            first_changed = int(
                min(
                    sequence_positions
                )
            )


            last_changed = int(
                max(
                    sequence_positions
                )
            )


            changed_span = int(
                last_changed
                -
                first_changed
                +
                1
            )


        else:

            first_changed = None
            last_changed = None
            changed_span = 0


    else:

        exact_equal = False
        changed_count = None
        first_changed = None
        last_changed = None
        changed_span = None


    same_total_token_count = (
        active_tokens
        ==
        factual_active_tokens
    )


    semantic_hash_same = (
        candidate_reasoning.semantic_hash()
        ==
        FACTUAL_REASONING.semantic_hash()
    )


    surface_hash_changed = (
        candidate_reasoning.surface_hash()
        !=
        FACTUAL_REASONING.surface_hash()
    )


    # Preferred controls:
    #
    # - semantic identity preserved
    # - surface text changed
    # - same total token count
    # - same tensor shape
    # - token sequence genuinely changed
    #
    preferred = bool(
        semantic_hash_same
        and
        surface_hash_changed
        and
        same_total_token_count
        and
        same_shape
        and
        not exact_equal
    )


    record = {
        "candidate_text":
            candidate_text,

        "semantic_hash_same":
            semantic_hash_same,

        "surface_hash_changed":
            surface_hash_changed,

        "active_token_count":
            active_tokens,

        "same_total_token_count_as_factual":
            same_total_token_count,

        "same_token_shape_as_factual":
            same_shape,

        "token_sequence_exactly_equal_to_factual":
            exact_equal,

        "changed_token_count":
            changed_count,

        "first_changed_token_position":
            first_changed,

        "last_changed_token_position":
            last_changed,

        "changed_token_span":
            changed_span,

        "token_sha256":
            sha256_tensor(
                candidate_tokens
            ),

        "model_task_text":
            condition.model_task_text(),

        "preferred_control_candidate":
            preferred,
    }


    records.append(
        record
    )


    print(
        "\n" + "-" * 78
    )

    print(
        "Candidate:",
        candidate_text,
    )

    print(
        "Active tokens:",
        active_tokens,
    )

    print(
        "Same total token count:",
        same_total_token_count,
    )

    print(
        "Same token shape:",
        same_shape,
    )

    print(
        "Token sequence equal:",
        exact_equal,
    )

    print(
        "Changed token count:",
        changed_count,
    )

    print(
        "Changed positions:",
        first_changed,
        "to",
        last_changed,
    )

    print(
        "Changed span:",
        changed_span,
    )

    print(
        "Semantic identity preserved:",
        semantic_hash_same,
    )

    print(
        "Preferred candidate:",
        preferred,
    )


# ============================================================
# Rank preferred candidates
# ============================================================

preferred_records = [
    record

    for record in records

    if record[
        "preferred_control_candidate"
    ]
]


preferred_records = sorted(
    preferred_records,

    key=lambda record: (
        (
            record[
                "changed_token_count"
            ]
            if record[
                "changed_token_count"
            ]
            is not None
            else 10**9
        ),

        (
            record[
                "changed_token_span"
            ]
            if record[
                "changed_token_span"
            ]
            is not None
            else 10**9
        ),

        record[
            "candidate_text"
        ],
    ),
)


# ============================================================
# Aggregate
# ============================================================

aggregate = {
    "num_candidates":
        len(
            records
        ),

    "factual_active_token_count":
        factual_active_tokens,

    "num_same_length_candidates":
        int(
            sum(
                record[
                    "same_total_token_count_as_factual"
                ]

                for record
                in records
            )
        ),

    "num_preferred_control_candidates":
        len(
            preferred_records
        ),

    "preferred_candidate_ranking":
        [
            {
                "candidate_text":
                    record[
                        "candidate_text"
                    ],

                "changed_token_count":
                    record[
                        "changed_token_count"
                    ],

                "first_changed_token_position":
                    record[
                        "first_changed_token_position"
                    ],

                "last_changed_token_position":
                    record[
                        "last_changed_token_position"
                    ],

                "changed_token_span":
                    record[
                        "changed_token_span"
                    ],
            }

            for record
            in preferred_records
        ],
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
        1,

    "experiment":
        (
            "semantics-preserving paraphrase "
            "token-alignment audit"
        ),

    "factual": {
        "q_t_surface":
            FACTUAL_REASONING.q_t.text,

        "q_t_semantic_id":
            FACTUAL_REASONING.q_t.concept_id,

        "active_token_count":
            factual_active_tokens,

        "token_sha256":
            sha256_tensor(
                factual_tokens
            ),

        "model_task_text":
            factual_text,
    },

    "candidates":
        records,

    "aggregate":
        aggregate,

    "model_weights_loaded":
        False,

    "model_inferences":
        0,

    "simulator_actions":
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


# ============================================================
# Print summary
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "PARAPHRASE AUDIT SUMMARY"
)

print("=" * 78)


print(
    "Candidates tested:",
    aggregate[
        "num_candidates"
    ],
)


print(
    "Factual active tokens:",
    aggregate[
        "factual_active_token_count"
    ],
)


print(
    "Same-length candidates:",
    aggregate[
        "num_same_length_candidates"
    ],
)


print(
    "Preferred control candidates:",
    aggregate[
        "num_preferred_control_candidates"
    ],
)


print(
    "\nPreferred ranking:"
)


for index, record in enumerate(
    preferred_records,
    start=1,
):

    print(
        f"{index}. "
        f"{record['candidate_text']} "
        f"| changed tokens="
        f"{record['changed_token_count']} "
        f"| positions="
        f"{record['first_changed_token_position']}"
        f"-"
        f"{record['last_changed_token_position']}"
    )


print(
    "\nReport:",
    REPORT_PATH,
)


if len(
    preferred_records
) >= 2:

    print(
        "\nPARAPHRASE CONTROL "
        "CANDIDATE AUDIT: PASS"
    )

else:

    print(
        "\nPARAPHRASE CONTROL "
        "CANDIDATE AUDIT: "
        "NEEDS MORE CANDIDATES"
    )
