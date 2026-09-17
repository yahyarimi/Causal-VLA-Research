"""
Day 3 - VLA Policy Interface Test

Tests the thesis policy abstraction without
loading OpenVLA-7B.

The purpose is to prove that LIBERO can interact
with a generic policy interface:

    image + instruction
        -> policy
        -> action
        -> env.step()

and that the same interface can later optionally
include explicit reasoning.
"""

import os
import sys
from pathlib import Path

import numpy as np


os.environ.setdefault(
    "MUJOCO_GL",
    "egl",
)


# ==============================================================
# Paths
# ==============================================================

HOME = Path.home()

PROJECT_ROOT = (
    HOME / "msc_thesis/project"
)

OPENVLA_ROOT = (
    HOME / "msc_thesis/third_party/openvla"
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

from src.policies.vla_policy_interface import (
    MockReasoningVLAPolicy,
    MockVLAPolicy,
    PolicyInput,
)


# ==============================================================
# Configuration
# ==============================================================

SUITE_NAME = "libero_spatial"

TASK_ID = 0

INIT_STATE_ID = 0

WAIT_STEPS = 10

OPENVLA_RESOLUTION = 224


# Small safe diagnostic action.

TEST_ACTION = np.array(
    [
        0.10,   # +X
        0.00,   # Y
        0.00,   # Z
        0.00,   # Rx
        0.00,   # Ry
        0.00,   # Rz
       -1.00,   # open gripper
    ],
    dtype=np.float32,
)


print("=" * 80)
print("DAY 3 - VLA POLICY INTERFACE TEST")
print("=" * 80)


# ==============================================================
# Environment
# ==============================================================

benchmark_dict = (
    benchmark.get_benchmark_dict()
)

task_suite = (
    benchmark_dict[SUITE_NAME]()
)

task = task_suite.get_task(
    TASK_ID
)

env, instruction = get_libero_env(
    task,
    model_family="openvla",
    resolution=256,
)

initial_states = (
    task_suite.get_task_init_states(
        TASK_ID
    )
)

env.reset()

obs = env.set_init_state(
    initial_states[INIT_STATE_ID]
)


# ==============================================================
# Stabilize environment
# ==============================================================

dummy_action = (
    get_libero_dummy_action(
        "openvla"
    )
)

for _ in range(WAIT_STEPS):

    obs, reward, done, info = (
        env.step(dummy_action)
    )


# ==============================================================
# Construct OpenVLA-compatible image
# ==============================================================

image = get_libero_image(
    obs,
    OPENVLA_RESOLUTION,
)


print("\nInstruction:")
print(instruction)

print("\nPolicy image shape:")
print(image.shape)


# ==============================================================
# Baseline policy interface
# ==============================================================

baseline_policy = MockVLAPolicy(
    TEST_ACTION
)

baseline_input = PolicyInput(
    image=image,
    instruction=instruction,
)

baseline_output = baseline_policy.predict(
    baseline_input
)


print("\nBaseline policy output:")
print(baseline_output.action)

print("\nBaseline metadata:")
print(baseline_output.metadata)


"""# ==============================================================
# Execute baseline action
# ==============================================================

eef_before = (
    obs["robot0_eef_pos"].copy()
)

obs_after, reward, done, info = (
    env.step(
        baseline_output.action.tolist()
    )
)

eef_after = (
    obs_after["robot0_eef_pos"].copy()
)

eef_delta = (
    eef_after - eef_before
)"""

# ==============================================================
# Execute baseline action for multiple control steps
# ==============================================================

eef_before = obs["robot0_eef_pos"].copy()

NUM_ACTION_STEPS = 10

obs_after = obs

for _ in range(NUM_ACTION_STEPS):

    obs_after, reward, done, info = env.step(
        baseline_output.action.tolist()
    )

eef_after = obs_after["robot0_eef_pos"].copy()

eef_delta = eef_after - eef_before

np.set_printoptions(
    precision=8,
    suppress=False,
)

print("\nNumber of executed policy steps:")
print(NUM_ACTION_STEPS)


print("\nEEF before:")
print(eef_before)

print("\nEEF after:")
print(eef_after)

print("\nEEF delta:")
print(eef_delta)


# ==============================================================
# Reasoning-conditioned interface test
# ==============================================================

reasoning_policy = (
    MockReasoningVLAPolicy(
        TEST_ACTION
    )
)

reasoning_text = (
    "The target bowl is between "
    "the plate and the ramekin; "
    "move the end-effector toward it."
)

reasoning_input = PolicyInput(
    image=image,
    instruction=instruction,
    reasoning=reasoning_text,
)

reasoning_output = (
    reasoning_policy.predict(
        reasoning_input
    )
)


print("\nReasoning-conditioned interface:")
print(
    reasoning_output.reasoning_used
)

print("\nReasoning policy action:")
print(
    reasoning_output.action
)

print("\nSupports explicit reasoning:")
print(
    reasoning_policy.supports_reasoning
)


# ==============================================================
# Interface validation tests
# ==============================================================

print("\nAction shape validation:")
print(
    baseline_output.action.shape
)

print("\nAction finite:")
print(
    np.all(
        np.isfinite(
            baseline_output.action
        )
    )
)


env.close()


print("\n" + "=" * 80)
print("POLICY INTERFACE TEST COMPLETE")
print("=" * 80)
