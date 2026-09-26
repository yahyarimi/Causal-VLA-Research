"""
September 26 — Block 4, Stage 1B

Extended lexical paraphrase/token-alignment audit.

Goal
----
Find multiple semantics-preserving surface-form controls that:

1. preserve the semantic concept ID;
2. preserve total token count where possible;
3. preserve tensor shape;
4. change a small localized number of tokens;
5. remain distinct from the factual token sequence.

No model weights are loaded.
No model inference is performed.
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
    / "extended_paraphrase_candidate_audit.json"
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
# Candidate bank
# ============================================================

# These retain the SAME semantic concept IDs as the
# corresponding factual reasoning fields.
#
# They are lexical/surface controls, not semantic interventions.

CANDIDATES = {

    "q_t": [
        "advance",
        "near",
        "approaching",
        "proceed",
        "progress",
        "close in",
        "draw closer",
        "move close",
        "move near",
        "move inward",
        "go near",
        "get near",
        "come near",
        "move forward",
        "advance closer",
    ],

    "u_t": [
        "advance gripper open",
        "move closer gripper open",
        "move near gripper open",
        "approach with gripper open",
        "advance with gripper open",
        "move toward gripper open",
        "near target gripper open",
        "approach target gripper open",
        "close in gripper open",
    ],

    "g_t": [
        "prepared grasp",
        "grasp ready",
        "ready gripping",
        "prepared gripping",
        "ready pickup",
        "pickup ready",
        "ready to grasp",
        "prepared to grasp",
    ],
}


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
# Observation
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
# Preprocessors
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
# Factual token reference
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
    "EXTENDED PARAPHRASE / "
    "TOKEN-ALIGNMENT AUDIT"
)

print("=" * 78)


print(
    "\nFactual active tokens:",
    factual_active_tokens,
)

print(
    "Factual token SHA256:",
    sha256_tensor(
        factual_tokens
    ),
)


# ============================================================
# Audit all candidates
# ============================================================

records = []


for field, candidate_texts in (
    CANDIDATES.items()
):

    factual_value = getattr(
        FACTUAL_REASONING,
        field,
    )


    print(
        "\n" + "=" * 78
    )

    print(
        "FIELD:",
        field,
    )

    print(
        "Factual surface:",
        factual_value.text,
    )

    print(
        "Semantic ID:",
        factual_value.concept_id,
    )

    print(
        "=" * 78
    )


    for candidate_text in candidate_texts:

        candidate_reasoning = (
            FACTUAL_REASONING.replace_field(
                field,

                ReasoningValue(
                    concept_id=
                        factual_value.concept_id,

                    text=
                        candidate_text,
                ),
            )
        )


        condition = InferenceCondition(
            condition_id=(
                f"surface_{field}_"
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


        batch = (
            make_batch(
                condition.model_task_text()
            )
        )


        tokens = (
            batch[
                "observation.language.tokens"
            ]
            .detach()
            .cpu()
        )


        mask = (
            batch[
                "observation.language.attention_mask"
            ]
            .detach()
            .cpu()
        )


        active_tokens = int(
            mask
            .to(
                dtype=torch.int64
            )
            .sum()
            .item()
        )


        same_shape = (
            factual_tokens.shape
            ==
            tokens.shape
        )


        if same_shape:

            equality = (
                factual_tokens
                ==
                tokens
            )


            exact_equal = bool(
                torch.equal(
                    factual_tokens,
                    tokens,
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


        same_token_count = (
            active_tokens
            ==
            factual_active_tokens
        )


        preferred = bool(
            semantic_hash_same
            and
            surface_hash_changed
            and
            same_token_count
            and
            same_shape
            and
            not exact_equal
        )


        minimal = bool(
            preferred
            and
            changed_count is not None
            and
            changed_count <= 2
            and
            changed_span is not None
            and
            changed_span <= 2
        )


        record = {
            "field":
                field,

            "factual_text":
                factual_value.text,

            "candidate_text":
                candidate_text,

            "semantic_concept_id":
                factual_value.concept_id,

            "semantic_hash_same":
                semantic_hash_same,

            "surface_hash_changed":
                surface_hash_changed,

            "active_token_count":
                active_tokens,

            "same_total_token_count_as_factual":
                same_token_count,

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
                    tokens
                ),

            "model_task_text":
                condition.model_task_text(),

            "preferred_control_candidate":
                preferred,

            "minimal_token_control":
                minimal,
        }


        records.append(
            record
        )


        print(
            "\nCandidate:",
            candidate_text,
        )

        print(
            "  active tokens:",
            active_tokens,
        )

        print(
            "  same total length:",
            same_token_count,
        )

        print(
            "  token sequence equal:",
            exact_equal,
        )

        print(
            "  changed tokens:",
            changed_count,
        )

        print(
            "  changed positions:",
            first_changed,
            "to",
            last_changed,
        )

        print(
            "  preferred:",
            preferred,
        )

        print(
            "  minimal token control:",
            minimal,
        )


# ============================================================
# Rankings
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
            "field"
        ],

        record[
            "candidate_text"
        ],
    ),
)


minimal_records = [
    record

    for record in preferred_records

    if record[
        "minimal_token_control"
    ]
]


field_counts = {
    field:
        int(
            sum(
                record[
                    "preferred_control_candidate"
                ]
                and
                record[
                    "field"
                ]
                ==
                field

                for record
                in records
            )
        )

    for field in CANDIDATES
}


# ============================================================
# Save
# ============================================================

aggregate = {
    "num_candidates":
        len(
            records
        ),

    "factual_active_token_count":
        factual_active_tokens,

    "num_preferred_candidates":
        len(
            preferred_records
        ),

    "num_minimal_token_controls":
        len(
            minimal_records
        ),

    "preferred_candidates_by_field":
        field_counts,

    "preferred_ranking":
        [
            {
                "field":
                    record[
                        "field"
                    ],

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

                "minimal_token_control":
                    record[
                        "minimal_token_control"
                    ],
            }

            for record
            in preferred_records
        ],
}


report = {
    "calendar_date":
        "2026-09-26",

    "block":
        4,

    "stage":
        "1B",

    "experiment":
        (
            "extended semantics-preserving lexical "
            "control token-alignment audit"
        ),

    "factual_active_token_count":
        factual_active_tokens,

    "records":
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
# Summary
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "EXTENDED PARAPHRASE AUDIT SUMMARY"
)

print("=" * 78)


print(
    "Candidates tested:",
    aggregate[
        "num_candidates"
    ],
)


print(
    "Preferred same-length controls:",
    aggregate[
        "num_preferred_candidates"
    ],
)


print(
    "Minimal <=2-token controls:",
    aggregate[
        "num_minimal_token_controls"
    ],
)


print(
    "\nPreferred candidates by field:"
)


for field, count in (
    field_counts.items()
):

    print(
        f"  {field}: {count}"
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
        f"{record['field']} | "
        f"{record['candidate_text']} | "
        f"changed="
        f"{record['changed_token_count']} | "
        f"positions="
        f"{record['first_changed_token_position']}"
        f"-"
        f"{record['last_changed_token_position']} | "
        f"minimal="
        f"{record['minimal_token_control']}"
    )


print(
    "\nReport:",
    REPORT_PATH,
)


if len(
    minimal_records
) >= 3:

    print(
        "\nEXTENDED PARAPHRASE "
        "CONTROL AUDIT: PASS"
    )

else:

    print(
        "\nEXTENDED PARAPHRASE "
        "CONTROL AUDIT: "
        "NEEDS FURTHER SEARCH"
    )
