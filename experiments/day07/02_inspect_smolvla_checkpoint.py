"""
Day 7: SmolVLA checkpoint feasibility inspection.

This script downloads only small configuration files.

It does NOT:
- Download model weights
- Load a neural network
- Modify the existing Conda environment
- Download the LIBERO demonstration dataset
"""

import json
from pathlib import Path
from datetime import datetime, timezone

from huggingface_hub import (
    HfApi,
    hf_hub_download,
)


PROJECT_ROOT = (
    Path.home()
    / "msc_thesis"
    / "project"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/day07/smolvla_metadata"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


MODEL_ID = (
    "HuggingFaceVLA/smolvla_libero"
)


CONFIG_FILES = [
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
]


def read_json(path):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


def main():

    print("=" * 70)

    print(
        "DAY 7: SMOLVLA CHECKPOINT INSPECTION"
    )

    print("=" * 70)

    api = HfApi()

    print(
        "\nInspecting model:",
        MODEL_ID
    )

    # Fetch repository metadata without downloading weights.

    model_info = api.model_info(
        repo_id=MODEL_ID,
        files_metadata=True,
    )

    revision = model_info.sha

    print(
        "\nExact checkpoint revision:"
    )

    print(revision)

    print(
        "\nRepository files:"
    )

    repository_files = []

    for item in model_info.siblings:

        file_info = {
            "filename": item.rfilename,
            "size_bytes": item.size,
        }

        repository_files.append(
            file_info
        )

        print(file_info)


    # Download only the small configuration files.

    configurations = {}

    for filename in CONFIG_FILES:

        print(
            "\nDownloading configuration:",
            filename
        )

        path = hf_hub_download(
            repo_id=MODEL_ID,
            filename=filename,
            revision=revision,
            local_dir=str(OUTPUT_DIR),
        )

        configurations[filename] = (
            read_json(path)
        )


    config = configurations[
        "config.json"
    ]

    print(
        "\n" + "=" * 70
    )

    print(
        "MODEL CONFIGURATION"
    )

    print(
        "=" * 70
    )

    important_fields = [
        "type",
        "device",
        "input_features",
        "output_features",
        "chunk_size",
        "n_action_steps",
        "num_steps",
        "vlm_model_name",
        "freeze_vision_encoder",
        "train_expert_only",
    ]


    for key in important_fields:

        print(
            f"\n{key}:"
        )

        print(
            json.dumps(
                config.get(key),
                indent=2,
            )
        )


    # Save the complete inspection results.

    results = {
        "inspection_timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "model_id":
            MODEL_ID,

        "checkpoint_revision":
            revision,

        "repository_files":
            repository_files,

        "configuration":
            config,

        "preprocessor":
            configurations[
                "policy_preprocessor.json"
            ],

        "postprocessor":
            configurations[
                "policy_postprocessor.json"
            ],

        "model_weights_downloaded":
            False,

        "model_loaded":
            False,
    }


    output_path = (
        OUTPUT_DIR
        / "inspection_results.json"
    )


    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )


    print(
        "\nInspection saved:"
    )

    print(
        output_path
    )

    print(
        "\nCheckpoint metadata inspection complete."
    )


if __name__ == "__main__":

    main()
