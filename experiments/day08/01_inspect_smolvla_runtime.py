"""
Day 8: Inspect the installed SmolVLA runtime.

Purpose:
- Verify installed LeRobot version.
- Inspect pretrained loading and action-selection signatures.
- Inspect the processor factory interface.
- Read the checkpoint's preprocessing configuration.
- Record the exact model-loading contract.

No model weights are downloaded or loaded.
"""

import inspect
import json
import subprocess
from pathlib import Path

import torch

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)

from lerobot.policies.factory import (
    make_pre_post_processors,
)


HOME = Path.home()

PROJECT_ROOT = (
    HOME / "msc_thesis" / "project"
)

LEROBOT_ROOT = (
    HOME / "msc_thesis" / "third_party" / "lerobot"
)

METADATA_ROOT = (
    PROJECT_ROOT
    / "outputs/day07/smolvla_metadata"
)


print("=" * 75)
print("DAY 8: SMOLVLA RUNTIME CONTRACT")
print("=" * 75)


# --------------------------------------------------
# Repository identity
# --------------------------------------------------

commit = subprocess.check_output(
    [
        "git",
        "-C",
        str(LEROBOT_ROOT),
        "rev-parse",
        "HEAD",
    ],
    text=True,
).strip()


print("\nLeRobot commit:")
print(commit)


# --------------------------------------------------
# Model-loading and inference APIs
# --------------------------------------------------

functions = [
    (
        "SmolVLAPolicy.from_pretrained",
        SmolVLAPolicy.from_pretrained,
    ),
    (
        "SmolVLAPolicy.select_action",
        SmolVLAPolicy.select_action,
    ),
    (
        "SmolVLAPolicy.predict_action_chunk",
        SmolVLAPolicy.predict_action_chunk,
    ),
    (
        "make_pre_post_processors",
        make_pre_post_processors,
    ),
]


print("\n" + "=" * 75)
print("FUNCTION SIGNATURES")
print("=" * 75)


for name, function in functions:

    print(f"\n{name}")

    print(
        inspect.signature(function)
    )

    print(
        "Source:",
        inspect.getsourcefile(function)
    )


# --------------------------------------------------
# Inspect relevant source implementations
# --------------------------------------------------

print("\n" + "=" * 75)
print("SOURCE IMPLEMENTATIONS")
print("=" * 75)


source_targets = [
    (
        "Pretrained model loading",
        SmolVLAPolicy.from_pretrained,
    ),
    (
        "Single-action selection",
        SmolVLAPolicy.select_action,
    ),
    (
        "Processor factory",
        make_pre_post_processors,
    ),
]


for name, function in source_targets:

    print(f"\n--- {name} ---")

    try:

        source = inspect.getsource(
            function
        )

        lines = source.splitlines()

        print(
            f"Total source lines: {len(lines)}"
        )

        # Print the beginning of the implementation.
        # This keeps the diagnostic output manageable.

        for line in lines[:75]:

            print(line)

        if len(lines) > 75:

            print(
                "\n...remaining source omitted..."
            )

    except Exception as exc:

        print(
            "Source inspection unavailable:",
            repr(exc)
        )


# --------------------------------------------------
# Checkpoint configuration
# --------------------------------------------------

print("\n" + "=" * 75)
print("CHECKPOINT CONFIGURATION")
print("=" * 75)


files = [
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
]


for filename in files:

    path = (
        METADATA_ROOT / filename
    )

    print(f"\nFile: {filename}")

    if not path.exists():

        print("FILE NOT FOUND")

        continue


    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)


    if filename == "config.json":

        selected = {
            key: data.get(key)
            for key in [
                "type",
                "device",
                "dtype",
                "chunk_size",
                "n_action_steps",
                "num_steps",
                "vlm_model_name",
                "input_features",
                "output_features",
            ]
        }

        print(
            json.dumps(
                selected,
                indent=2,
            )
        )

    else:

        # These files are small.
        # Display the entire processor configuration.

        print(
            json.dumps(
                data,
                indent=2,
            )
        )


# --------------------------------------------------
# Hardware
# --------------------------------------------------

print("\n" + "=" * 75)
print("CUDA MEMORY")
print("=" * 75)


print(
    "CUDA available:",
    torch.cuda.is_available()
)


if torch.cuda.is_available():

    free, total = (
        torch.cuda.mem_get_info()
    )

    print(
        "Total memory GiB:",
        round(
            total / 1024**3,
            3,
        )
    )

    print(
        "Free memory GiB:",
        round(
            free / 1024**3,
            3,
        )
    )


print("\n" + "=" * 75)
print("RUNTIME INSPECTION COMPLETE")
print("No model weights loaded.")
print("=" * 75)
