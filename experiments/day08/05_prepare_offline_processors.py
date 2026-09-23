"""
Day 8: Prepare and validate offline SmolVLA processors.

The original pretrained checkpoint remains unchanged.

This experiment:
1. Copies the pretrained processor configurations.
2. Preserves the original normalization statistics.
3. Redirects tokenization to the downloaded local backbone.
4. Changes preprocessing execution from CUDA to CPU.
5. Loads both processor pipelines offline.

No model inference is performed.
"""

import json
import shutil
from pathlib import Path

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors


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

OUTPUT = PROJECT / "outputs/day08"

RUNTIME.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("DAY 8: OFFLINE SMOLVLA PROCESSOR VALIDATION")
print("=" * 75)


# --------------------------------------------------
# Verify original checkpoint files
# --------------------------------------------------

required_files = [
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
]


for filename in required_files:

    source = CHECKPOINT / filename

    if not source.is_file():
        raise FileNotFoundError(source)


if not (BACKBONE / "tokenizer.json").is_file():

    raise FileNotFoundError(
        "Local backbone tokenizer is missing."
    )


# --------------------------------------------------
# Create separate runtime copies
# --------------------------------------------------

print("\nCreating independent processor copies...")


for filename in required_files:

    shutil.copy2(
        CHECKPOINT / filename,
        RUNTIME / filename,
    )


# --------------------------------------------------
# Modify only runtime preprocessing settings
# --------------------------------------------------

preprocessor_path = (
    RUNTIME / "policy_preprocessor.json"
)


with open(
    preprocessor_path,
    encoding="utf-8",
) as f:

    preprocessor_config = json.load(f)


tokenizer_updates = 0
device_updates = 0


for step in preprocessor_config["steps"]:

    name = step["registry_name"]

    if name == "tokenizer_processor":

        step["config"]["tokenizer_name"] = str(
            BACKBONE
        )

        tokenizer_updates += 1

    elif name == "device_processor":

        step["config"]["device"] = "cpu"

        device_updates += 1


assert tokenizer_updates == 1, (
    "Expected exactly one tokenizer processor."
)

assert device_updates == 1, (
    "Expected exactly one device processor."
)


with open(
    preprocessor_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        preprocessor_config,
        f,
        indent=2,
    )


print("Local tokenizer configured.")
print("Preprocessing device set to CPU.")


# --------------------------------------------------
# Verify normalization files were preserved
# --------------------------------------------------

print("\nVerifying normalization files...")


for filename in required_files[2:]:

    original = CHECKPOINT / filename
    runtime = RUNTIME / filename

    assert original.read_bytes() == runtime.read_bytes()

    print("Preserved:", filename)


# --------------------------------------------------
# Read the pretrained policy configuration
# --------------------------------------------------

config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
)

config.device = "cpu"
config.load_vlm_weights = False
config.vlm_model_name = str(BACKBONE)


# --------------------------------------------------
# Load the saved processor pipelines
# --------------------------------------------------

print("\nLoading pretrained processor pipelines...")


preprocessor, postprocessor = (
    make_pre_post_processors(
        config,
        pretrained_path=str(RUNTIME),
    )
)


print("\nPreprocessor steps:")

for step in preprocessor.steps:
    print(type(step).__name__)


print("\nPostprocessor steps:")

for step in postprocessor.steps:
    print(type(step).__name__)


# --------------------------------------------------
# Save experiment report
# --------------------------------------------------

report = {
    "checkpoint":
        str(CHECKPOINT),

    "runtime_processor_directory":
        str(RUNTIME),

    "local_backbone":
        str(BACKBONE),

    "execution_device":
        "cpu",

    "normalization_statistics_preserved":
        True,

    "original_checkpoint_modified":
        False,

    "preprocessor_loaded":
        True,

    "postprocessor_loaded":
        True,

    "preprocessor_steps": [
        type(step).__name__
        for step in preprocessor.steps
    ],

    "postprocessor_steps": [
        type(step).__name__
        for step in postprocessor.steps
    ],

    "model_inference_executed":
        False,
}


report_path = (
    OUTPUT
    / "smolvla_offline_processor_report.json"
)


with open(
    report_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
    )


print("\nReport saved:", report_path)

print("\n" + "=" * 75)
print("OFFLINE PROCESSOR VALIDATION PASSED")
print("No model inference performed.")
print("=" * 75)
