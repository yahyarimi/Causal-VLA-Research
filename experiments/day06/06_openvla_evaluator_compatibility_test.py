"""
Day 6 - OpenVLA Evaluator Compatibility Test

Purpose
-------
Verify that the OpenVLAPolicy adapter can replace the diagnostic
controller at the simulator-policy boundary used by the thesis
evaluation infrastructure.

No OpenVLA checkpoint is loaded.

A deterministic fake model-space prediction is passed through:

    PolicyInput
    -> OpenVLAPolicy
    -> official LIBERO gripper conversion
    -> env.step()
    -> TrialRecord-compatible result

This validates architecture only, not learned-model performance.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


# ==============================================================
# Environment
# ==============================================================

os.environ.setdefault(
    "MUJOCO_GL",
    "egl",
)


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
    / "openvla_evaluator_compatibility.json"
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

from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
)

from src.policies.openvla_policy import (
    OpenVLAPolicy,
    OpenVLAPolicyConfig,
)

from src.policies.vla_policy_interface import (
    PolicyInput,
)

from src.evaluation.trial_schema import (
    TrialRecord,
)


# ==============================================================
# Configuration
# ==============================================================

TASK_SUITE = "libero_spatial"

TASK_ID = 0

INIT_STATE_ID = 0

WAIT_STEPS = 10

ACTION_STEPS = 10


np.set_printoptions(
    precision=8,
    suppress=False,
)


# ==============================================================
# Fake learned-model predictor
# ==============================================================

class FakeLearnedOpenVLAPredictor:
    """
    Emulates a raw OpenVLA model-space output.

    Last dimension uses dataset-style gripper convention:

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
                0.00,
                0.00,
                0.00,
                0.00,
                0.00,
                0.99607843,
            ],
            dtype=np.float32,
        )


# ==============================================================
# Utility
# ==============================================================

def image_hash(image):

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


# ==============================================================
# LIBERO benchmark
# ==============================================================

benchmark_dict = (
    benchmark.get_benchmark_dict()
)

task_suite = (
    benchmark_dict[
        TASK_SUITE
    ]()
)

task = task_suite.get_task(
    TASK_ID
)

initial_states = (
    task_suite.get_task_init_states(
        TASK_ID
    )
)


# ==============================================================
# Environment
# ==============================================================

env, instruction = (
    get_libero_env(
        task,
        model_family="openvla",
        resolution=256,
    )
)


env.reset()


obs = env.set_init_state(
    initial_states[
        INIT_STATE_ID
    ]
)


dummy_action = (
    get_libero_dummy_action(
        "openvla"
    )
)


for _ in range(
    WAIT_STEPS
):

    (
        obs,
        reward,
        done,
        info,
    ) = env.step(
        dummy_action
    )


# ==============================================================
# OpenVLA-compatible input
# ==============================================================

image = get_libero_image(
    obs,
    224,
)


eef_before = np.asarray(
    obs[
        "robot0_eef_pos"
    ],
    dtype=np.float64,
).copy()


# ==============================================================
# OpenVLA policy
# ==============================================================

policy_config = (
    OpenVLAPolicyConfig(
        base_vla_name=(
            "/remote/checkpoints/"
            "openvla_libero_checkpoint"
        ),

        unnorm_key=
            TASK_SUITE,

        center_crop=True,
    )
)


policy = OpenVLAPolicy(
    predictor=(
        FakeLearnedOpenVLAPredictor()
    ),

    config=
        policy_config,
)


policy_input = PolicyInput(
    image=image,
    instruction=instruction,
)


policy_output = (
    policy.predict(
        policy_input
    )
)


raw_model_action = np.asarray(
    policy_output.metadata[
        "raw_model_action"
    ],
    dtype=np.float64,
)


env_action = np.asarray(
    policy_output.action,
    dtype=np.float64,
)


# ==============================================================
# Execute through normal simulator boundary
# ==============================================================

obs_after = obs


for _ in range(
    ACTION_STEPS
):

    (
        obs_after,
        reward,
        done,
        info,
    ) = env.step(
        env_action.tolist()
    )


eef_after = np.asarray(
    obs_after[
        "robot0_eef_pos"
    ],
    dtype=np.float64,
).copy()


eef_delta = (
    eef_after
    - eef_before
)


# ==============================================================
# Build TrialRecord
# ==============================================================

trial = TrialRecord(
    trial_id=(
        "libero_spatial_t0_s0_"
        "openvla_adapter_test"
    ),

    task_suite=
        TASK_SUITE,

    task_id=
        TASK_ID,

    init_state_id=
        INIT_STATE_ID,

    condition=
        "baseline_adapter_test",

    intervention_type=
        "none",

    policy_name=
        "openvla_adapter_fake_predictor",

    instruction=
        instruction,

    reasoning_text=
        "",

    target_entity=
        "",

    image_hash=
        image_hash(
            image
        ),

    initial_eef_x=
        float(
            eef_before[0]
        ),

    initial_eef_y=
        float(
            eef_before[1]
        ),

    initial_eef_z=
        float(
            eef_before[2]
        ),

    action_x=
        float(
            env_action[0]
        ),

    action_y=
        float(
            env_action[1]
        ),

    action_z=
        float(
            env_action[2]
        ),

    action_rx=
        float(
            env_action[3]
        ),

    action_ry=
        float(
            env_action[4]
        ),

    action_rz=
        float(
            env_action[5]
        ),

    action_gripper=
        float(
            env_action[6]
        ),

    eef_delta_x=
        float(
            eef_delta[0]
        ),

    eef_delta_y=
        float(
            eef_delta[1]
        ),

    eef_delta_z=
        float(
            eef_delta[2]
        ),

    # These target-specific metrics are deliberately not
    # evaluated in this adapter compatibility test.
    distance_before=
        0.0,

    distance_after=
        0.0,

    distance_reduction=
        0.0,

    action_target_alignment=
        0.0,

    physical_target_alignment=
        0.0,

    target_control_margin=
        0.0,

    task_success=
        bool(
            env.check_success()
        ),
)


# ==============================================================
# Assertions
# ==============================================================

assert (
    raw_model_action.shape
    == (7,)
)

assert (
    env_action.shape
    == (7,)
)


# First six components remain unchanged.
assert np.allclose(
    raw_model_action[:6],
    env_action[:6],
)


# Dataset-style OPEN -> LIBERO OPEN.
assert (
    env_action[6]
    == -1.0
)


# +X model action should cause a positive physical X displacement.
assert (
    eef_delta[0]
    > 0
)


trial_payload = (
    trial.to_dict()
)


assert (
    trial_payload[
        "policy_name"
    ]
    ==
    "openvla_adapter_fake_predictor"
)


assert (
    len(
        trial_payload
    )
    == 31
)


# ==============================================================
# Save
# ==============================================================

payload = {
    "checkpoint_loaded":
        False,

    "learned_model_result":
        False,

    "purpose":
        (
            "Validate that OpenVLAPolicy can "
            "connect directly to LIBERO and "
            "the canonical TrialRecord schema."
        ),

    "instruction":
        instruction,

    "image_shape":
        list(
            image.shape
        ),

    "image_sha256":
        image_hash(
            image
        ),

    "raw_model_action":
        raw_model_action.tolist(),

    "libero_action":
        env_action.tolist(),

    "eef_before":
        eef_before.tolist(),

    "eef_after":
        eef_after.tolist(),

    "eef_delta":
        eef_delta.tolist(),

    "positive_x_response":
        bool(
            eef_delta[0]
            > 0
        ),

    "trial_record_field_count":
        len(
            trial_payload
        ),

    "trial_record":
        trial_payload,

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


env.close()


# ==============================================================
# Display
# ==============================================================

print("=" * 80)
print("DAY 6 - OPENVLA EVALUATOR COMPATIBILITY TEST")
print("=" * 80)


print("\nInstruction:")
print(
    instruction
)


print("\nImage shape:")
print(
    image.shape
)


print("\nRaw model action:")
print(
    raw_model_action
)


print("\nFinal LIBERO action:")
print(
    env_action
)


print("\nEEF before:")
print(
    eef_before
)


print("\nEEF after:")
print(
    eef_after
)


print("\nEEF delta:")
print(
    eef_delta
)


print("\nPositive X physical response:")
print(
    eef_delta[0]
    > 0
)


print("\nTrialRecord field count:")
print(
    len(
        trial_payload
    )
)


print(
    "\nAll OpenVLA evaluator "
    "compatibility assertions passed."
)


print("\nSaved:")
print(
    OUTPUT_PATH
)


print("\n" + "=" * 80)
print("OPENVLA EVALUATOR COMPATIBILITY TEST COMPLETE")
print("=" * 80)
