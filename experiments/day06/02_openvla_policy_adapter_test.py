"""
Day 6 - OpenVLA Policy Adapter Validation

No OpenVLA checkpoint is loaded.

A deterministic fake predictor is used to verify:

1. PolicyInput -> OpenVLAPolicy
2. raw model action preservation
3. official OpenVLA LIBERO gripper conversion
4. final 7-D environment action
5. reasoning rejection for the baseline policy
"""

import json
import sys
from pathlib import Path

import numpy as np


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
    / "outputs/day06/openvla_adapter_test.json"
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
    OpenVLAPolicy,
    OpenVLAPolicyConfig,
    openvla_model_action_to_libero,
)

from src.policies.vla_policy_interface import (
    PolicyInput,
)


# ==============================================================
# Fake predictors
# ==============================================================

class FakeOpenPredictor:
    """
    Simulates OpenVLA raw output where dataset gripper is OPEN.

    Dataset convention:

        approximately 1 -> open
    """

    def __call__(
        self,
        image,
        instruction,
    ):

        return np.array(
            [
                +0.10,
                -0.20,
                +0.05,
                0.00,
                0.00,
                0.00,

                # Near the upper ActionTokenizer endpoint.
                0.99607843,
            ],
            dtype=np.float32,
        )


class FakeClosePredictor:
    """
    Simulates OpenVLA raw output where dataset gripper is CLOSE.

    Dataset convention:

        approximately 0 -> close
    """

    def __call__(
        self,
        image,
        instruction,
    ):

        return np.array(
            [
                -0.05,
                +0.10,
                0.00,
                0.00,
                0.00,
                0.00,
                0.0,
            ],
            dtype=np.float32,
        )


# ==============================================================
# Configuration
# ==============================================================

config = OpenVLAPolicyConfig(
    base_vla_name="openvla",

    unnorm_key="libero_spatial",

    center_crop=False,
)


# Dummy OpenVLA-compatible RGB input.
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
# OPEN test
# ==============================================================

open_policy = OpenVLAPolicy(
    predictor=FakeOpenPredictor(),
    config=config,
)


open_output = (
    open_policy.predict(
        policy_input
    )
)


open_raw = np.asarray(
    open_output.metadata[
        "raw_model_action"
    ],
    dtype=np.float64,
)


open_env = np.asarray(
    open_output.action,
    dtype=np.float64,
)


# ==============================================================
# CLOSE test
# ==============================================================

close_policy = OpenVLAPolicy(
    predictor=FakeClosePredictor(),
    config=config,
)


close_output = (
    close_policy.predict(
        policy_input
    )
)


close_raw = np.asarray(
    close_output.metadata[
        "raw_model_action"
    ],
    dtype=np.float64,
)


close_env = np.asarray(
    close_output.action,
    dtype=np.float64,
)


# ==============================================================
# Baseline reasoning rejection
# ==============================================================

reasoning_rejected = False


try:

    open_policy.predict(
        PolicyInput(
            image=image,
            instruction=instruction,
            reasoning=(
                "Target bowl is between "
                "the plate and ramekin."
            ),
        )
    )

except ValueError:

    reasoning_rejected = True


# ==============================================================
# Display
# ==============================================================

np.set_printoptions(
    precision=8,
    suppress=False,
)


print("=" * 80)
print("DAY 6 - OPENVLA POLICY ADAPTER TEST")
print("=" * 80)


print("\nOPEN case")
print("-" * 80)

print(
    "Raw model action:"
)

print(
    open_raw
)

print(
    "Final LIBERO action:"
)

print(
    open_env
)

print(
    "Raw gripper:"
)

print(
    open_raw[6]
)

print(
    "LIBERO gripper:"
)

print(
    open_env[6]
)


print("\nCLOSE case")
print("-" * 80)

print(
    "Raw model action:"
)

print(
    close_raw
)

print(
    "Final LIBERO action:"
)

print(
    close_env
)

print(
    "Raw gripper:"
)

print(
    close_raw[6]
)

print(
    "LIBERO gripper:"
)

print(
    close_env[6]
)


print("\nBaseline reasoning rejection")
print("-" * 80)

print(
    reasoning_rejected
)


# ==============================================================
# Assertions
# ==============================================================

assert (
    open_env.shape
    == (7,)
)

assert (
    close_env.shape
    == (7,)
)


# First six dimensions should remain unchanged.
assert np.allclose(
    open_raw[:6],
    open_env[:6],
)


assert np.allclose(
    close_raw[:6],
    close_env[:6],
)


# Dataset OPEN -> LIBERO OPEN.
assert (
    open_env[6]
    == -1.0
)


# Dataset CLOSE -> LIBERO CLOSE.
assert (
    close_env[6]
    == +1.0
)


# Standard OpenVLA baseline does not consume explicit reasoning.
assert reasoning_rejected


# ==============================================================
# Save output
# ==============================================================

payload = {
    "checkpoint_loaded":
        False,

    "config": {
        "base_vla_name":
            config.base_vla_name,

        "unnorm_key":
            config.unnorm_key,

        "center_crop":
            config.center_crop,
    },

    "open_case": {
        "raw_model_action":
            open_raw.tolist(),

        "libero_action":
            open_env.tolist(),

        "raw_gripper":
            float(
                open_raw[6]
            ),

        "libero_gripper":
            float(
                open_env[6]
            ),
    },

    "close_case": {
        "raw_model_action":
            close_raw.tolist(),

        "libero_action":
            close_env.tolist(),

        "raw_gripper":
            float(
                close_raw[6]
            ),

        "libero_gripper":
            float(
                close_env[6]
            ),
    },

    "reasoning_rejected_by_baseline":
        reasoning_rejected,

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
    "\nAll OpenVLA adapter assertions passed."
)

print("\nSaved:")
print(
    OUTPUT_PATH
)

print("\n" + "=" * 80)
print("OPENVLA POLICY ADAPTER TEST COMPLETE")
print("=" * 80)
