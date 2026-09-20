"""
Day 6 - Official OpenVLA Predictor Contract Test

This test exercises the real pinned OpenVLA inference helper:

    get_vla_action()

without loading OpenVLA-7B.

Only the processor and model object are replaced by lightweight
diagnostic fakes.

We verify:

1. Exact standard OpenVLA prompt.
2. Image reaches the processor correctly.
3. predict_action() receives the intended unnorm_key.
4. do_sample=False is preserved.
5. OfficialOpenVLAPredictor returns a 7-D raw model action.
6. OpenVLAPolicy performs the final LIBERO gripper conversion.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch


# ==============================================================
# Paths
# ==============================================================

HOME = Path.home()

PROJECT_ROOT = (
    HOME
    / "msc_thesis"
    / "project"
)

OPENVLA_ROOT = (
    HOME
    / "msc_thesis"
    / "third_party"
    / "openvla"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs/day06/"
    / "official_predictor_contract.json"
)


sys.path.insert(
    0,
    str(PROJECT_ROOT),
)

sys.path.insert(
    0,
    str(OPENVLA_ROOT),
)


# ==============================================================
# Imports
# ==============================================================

from src.policies.openvla_policy import (
    OfficialOpenVLAPredictor,
    OpenVLAPolicy,
    OpenVLAPolicyConfig,
)

from src.policies.vla_policy_interface import (
    PolicyInput,
)


# ==============================================================
# Diagnostic fake processor output
# ==============================================================

class FakeBatch(dict):
    """
    Minimal dictionary-like processor output implementing .to(),
    matching the interface expected by get_vla_action().
    """

    def __init__(self):
        super().__init__()

        self["input_ids"] = torch.tensor(
            [[1, 2, 3]],
            dtype=torch.long,
        )

        self.to_device = None
        self.to_dtype = None


    def to(
        self,
        device,
        dtype=None,
    ):
        self.to_device = str(device)
        self.to_dtype = str(dtype)

        return self


# ==============================================================
# Fake processor
# ==============================================================

class FakeProcessor:

    def __init__(self):
        self.last_prompt = None
        self.last_image_size = None
        self.last_image_mode = None
        self.last_batch = None


    def __call__(
        self,
        prompt,
        image,
    ):

        self.last_prompt = prompt

        self.last_image_size = (
            image.size
        )

        self.last_image_mode = (
            image.mode
        )

        self.last_batch = (
            FakeBatch()
        )

        return self.last_batch


# ==============================================================
# Fake OpenVLA model
# ==============================================================

class FakeVLA:

    def __init__(self):
        self.last_unnorm_key = None
        self.last_do_sample = None
        self.last_input_ids = None


    def predict_action(
        self,
        input_ids=None,
        unnorm_key=None,
        **kwargs,
    ):

        self.last_unnorm_key = (
            unnorm_key
        )

        self.last_do_sample = (
            kwargs.get(
                "do_sample"
            )
        )

        self.last_input_ids = (
            input_ids.detach()
            .cpu()
            .numpy()
            .tolist()
        )


        # Dataset-style raw OpenVLA action.
        return np.array(
            [
                0.03,
                -0.04,
                0.02,
                0.01,
                0.00,
                -0.01,
                0.99607843,
            ],
            dtype=np.float32,
        )


# ==============================================================
# Configuration
# ==============================================================

CHECKPOINT_IDENTIFIER = (
    "/remote/checkpoints/"
    "openvla_libero_checkpoint"
)


config = OpenVLAPolicyConfig(
    # IMPORTANT:
    # Official get_action() passes pretrained_checkpoint
    # as the base_vla_name argument.
    base_vla_name=(
        CHECKPOINT_IDENTIFIER
    ),

    unnorm_key="libero_spatial",

    # Match official LIBERO evaluator default.
    center_crop=True,
)


processor = FakeProcessor()

vla = FakeVLA()


predictor = OfficialOpenVLAPredictor(
    vla=vla,
    processor=processor,
    config=config,
)


policy = OpenVLAPolicy(
    predictor=predictor,
    config=config,
)


# ==============================================================
# Input
# ==============================================================

image = np.zeros(
    (224, 224, 3),
    dtype=np.uint8,
)


instruction = (
    "pick up the black bowl between "
    "the plate and the ramekin and "
    "place it on the plate"
)


policy_input = PolicyInput(
    image=image,
    instruction=instruction,
)


# ==============================================================
# Run exact official path
# ==============================================================

output = policy.predict(
    policy_input
)


raw_action = np.asarray(
    output.metadata[
        "raw_model_action"
    ],
    dtype=np.float64,
)


libero_action = np.asarray(
    output.action,
    dtype=np.float64,
)


# ==============================================================
# Expected prompt
# ==============================================================

expected_prompt = (
    "In: What action should the robot take to "
    + instruction.lower()
    + "?\nOut:"
)


# ==============================================================
# Display
# ==============================================================

np.set_printoptions(
    precision=8,
    suppress=False,
)


print("=" * 80)
print("DAY 6 - OFFICIAL OPENVLA PREDICTOR CONTRACT TEST")
print("=" * 80)


print("\nCheckpoint identifier:")
print(
    CHECKPOINT_IDENTIFIER
)


print("\nCaptured prompt:")
print("-" * 80)

print(
    processor.last_prompt
)


print("\nExpected prompt:")
print("-" * 80)

print(
    expected_prompt
)


print("\nPrompt exact match:")
print(
    processor.last_prompt
    == expected_prompt
)


print("\nProcessor image size:")
print(
    processor.last_image_size
)


print("\nProcessor image mode:")
print(
    processor.last_image_mode
)


print("\nProcessor .to() device:")
print(
    processor.last_batch.to_device
)


print("\nProcessor .to() dtype:")
print(
    processor.last_batch.to_dtype
)


print("\nCaptured unnorm_key:")
print(
    vla.last_unnorm_key
)


print("\nCaptured do_sample:")
print(
    vla.last_do_sample
)


print("\nCaptured input IDs:")
print(
    vla.last_input_ids
)


print("\nRaw OpenVLA action:")
print(
    raw_action
)


print("\nFinal LIBERO action:")
print(
    libero_action
)


# ==============================================================
# Assertions
# ==============================================================

assert (
    processor.last_prompt
    == expected_prompt
)


assert (
    processor.last_image_size
    == (224, 224)
)


assert (
    processor.last_image_mode
    == "RGB"
)


assert (
    processor.last_batch.to_dtype
    == str(
        torch.bfloat16
    )
)


assert (
    vla.last_unnorm_key
    == "libero_spatial"
)


assert (
    vla.last_do_sample
    is False
)


assert (
    raw_action.shape
    == (7,)
)


assert (
    libero_action.shape
    == (7,)
)


# First six dimensions stay unchanged.
assert np.allclose(
    raw_action[:6],
    libero_action[:6],
)


# Dataset OPEN -> LIBERO OPEN.
assert (
    libero_action[6]
    == -1.0
)


# ==============================================================
# Save
# ==============================================================

payload = {
    "checkpoint_loaded":
        False,

    "official_get_vla_action_exercised":
        True,

    "checkpoint_identifier":
        CHECKPOINT_IDENTIFIER,

    "center_crop":
        config.center_crop,

    "unnorm_key":
        vla.last_unnorm_key,

    "prompt":
        processor.last_prompt,

    "prompt_exact_match":
        (
            processor.last_prompt
            == expected_prompt
        ),

    "processor_image_size":
        list(
            processor.last_image_size
        ),

    "processor_image_mode":
        processor.last_image_mode,

    "processor_device":
        processor.last_batch.to_device,

    "processor_dtype":
        processor.last_batch.to_dtype,

    "do_sample":
        vla.last_do_sample,

    "raw_model_action":
        raw_action.tolist(),

    "libero_action":
        libero_action.tolist(),

    "all_assertions_passed":
        True,
}


with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        payload,
        f,
        indent=2,
    )


print(
    "\nAll official predictor "
    "contract assertions passed."
)

print("\nSaved:")
print(
    OUTPUT_PATH
)

print("\n" + "=" * 80)
print("OFFICIAL PREDICTOR CONTRACT TEST COMPLETE")
print("=" * 80)
