"""
Day 8: Verify the learned SmolVLA action interface.

This experiment:
1. Reads the previously generated genuine learned action.
2. Registers the SmolVLA policy configuration correctly.
3. Inspects the official LIBERO action postprocessor.
4. Checks the action against the simulator's declared bounds.
5. Documents a possible clipped action for future experiments.

No neural network is loaded.
No inference or simulator action is executed.
"""

import inspect
import json
from pathlib import Path

import numpy as np

# IMPORTANT:
# Import SmolVLAPolicy before loading its configuration.
# This registers the SmolVLA configuration type.

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)

from lerobot.configs.policies import PreTrainedConfig

from lerobot.envs import make_env_pre_post_processors
from lerobot.envs.configs import LiberoEnv


HOME = Path.home()

PROJECT = HOME / "msc_thesis/project"

CHECKPOINT = (
    HOME / "msc_thesis/checkpoints/smolvla_libero"
)

OUTPUT = PROJECT / "outputs/day08"

INPUT_REPORT = (
    OUTPUT / "first_smolvla_inference_report.json"
)

OUTPUT_REPORT = (
    OUTPUT / "smolvla_action_interface_report.json"
)


print("=" * 70)
print("DAY 8: CORRECTED ACTION-INTERFACE AUDIT")
print("=" * 70)


# --------------------------------------------------
# Read the previous genuine prediction
# --------------------------------------------------

with open(INPUT_REPORT, encoding="utf-8") as f:
    inference_report = json.load(f)


assert inference_report["model_loaded"]
assert inference_report["inference_executed"]


action = np.asarray(
    inference_report["predicted_action"],
    dtype=np.float32,
)


assert action.shape == (7,)
assert np.all(np.isfinite(action))


print("\nPreviously generated learned action:")

for index, value in enumerate(action):
    print(f"a[{index}] = {value:.8f}")


# --------------------------------------------------
# Verify configuration registration
# --------------------------------------------------

print("\nRegistered policy types:")

registered = PreTrainedConfig.get_known_choices()

print(list(registered.keys()))

assert "smolvla" in registered


print("\nLoading SmolVLA configuration...")


config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
)

config.device = "cpu"


print("Configuration type:", type(config).__name__)


# --------------------------------------------------
# Inspect official environment processors
# --------------------------------------------------

env_config = LiberoEnv(
    task="libero_spatial",
    observation_height=256,
    observation_width=256,
)


env_preprocessor, env_postprocessor = (
    make_env_pre_post_processors(
        env_config,
        config,
    )
)


print("\nOfficial environment preprocessor:")

for step in env_preprocessor.steps:
    print(type(step).__name__)


print("\nOfficial environment postprocessor:")

if env_postprocessor.steps:

    for step in env_postprocessor.steps:
        print(type(step).__name__)

else:

    print("No action-transformation steps.")


print("\nOfficial processor factory implementation:")

print(
    inspect.getsource(
        env_config.get_env_processors
    )
)


# --------------------------------------------------
# Check simulator action limits
# --------------------------------------------------

ACTION_LOW = -1.0
ACTION_HIGH = 1.0


outside = np.flatnonzero(
    (action < ACTION_LOW)
    |
    (action > ACTION_HIGH)
).tolist()


print("\nAction components outside [-1, 1]:")

print(outside)


# Calculate a candidate bounded action.
#
# IMPORTANT:
# This is a diagnostic calculation.
# It is NOT evidence that official LeRobot
# evaluation automatically clips actions.

bounded_action = np.clip(
    action,
    ACTION_LOW,
    ACTION_HIGH,
)


difference = np.abs(
    bounded_action - action
)


print("\nCandidate bounded action:")

print(bounded_action.tolist())


print("\nAbsolute change caused by bounding:")

print(difference.tolist())


# --------------------------------------------------
# Save results
# --------------------------------------------------

report = {
    "checkpoint_revision":
        inference_report["checkpoint_revision"],

    "original_inference_report":
        str(INPUT_REPORT),

    "registered_policy_types":
        list(registered.keys()),

    "configuration_type":
        type(config).__name__,

    "environment":
        "libero_spatial",

    "environment_postprocessor_steps": [
        type(step).__name__
        for step in env_postprocessor.steps
    ],

    "declared_action_bounds": [
        ACTION_LOW,
        ACTION_HIGH,
    ],

    "original_learned_action":
        action.tolist(),

    "out_of_range_indices":
        outside,

    "candidate_bounded_action":
        bounded_action.tolist(),

    "absolute_bounding_difference":
        difference.tolist(),

    "candidate_bounding_applied_to_simulator":
        False,

    "model_loaded_during_audit":
        False,

    "inference_executed_during_audit":
        False,

    "simulator_action_executed":
        False,
}


with open(
    OUTPUT_REPORT,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
    )


print("\nReport saved:", OUTPUT_REPORT)

print("\n" + "=" * 70)
print("ACTION-INTERFACE AUDIT COMPLETE")
print("=" * 70)
