"""
Day 7: Verify LIBERO observations against SmolVLA requirements.

This script:
- Loads the existing LIBERO simulator.
- Inspects both camera observations.
- Examines robot proprioceptive information.
- Reads the pinned SmolVLA checkpoint configuration.
- Saves a structured compatibility report.

It does not download model weights or load a VLA.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np


os.environ.setdefault("MUJOCO_GL", "egl")


HOME = Path.home()

PROJECT_ROOT = HOME / "msc_thesis" / "project"

OPENVLA_ROOT = (
    HOME / "msc_thesis" / "third_party" / "openvla"
)

METADATA_DIR = (
    PROJECT_ROOT / "outputs/day07/smolvla_metadata"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs/day07"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(OPENVLA_ROOT))


from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_env,
    get_libero_dummy_action,
)


# --------------------------------------------------
# Load checkpoint configuration
# --------------------------------------------------

with open(
    METADATA_DIR / "config.json",
    "r",
    encoding="utf-8",
) as f:

    config = json.load(f)


with open(
    METADATA_DIR / "policy_preprocessor.json",
    "r",
    encoding="utf-8",
) as f:

    preprocessor = json.load(f)


with open(
    METADATA_DIR / "policy_postprocessor.json",
    "r",
    encoding="utf-8",
) as f:

    postprocessor = json.load(f)


print("=" * 75)
print("DAY 7: SMOLVLA OBSERVATION COMPATIBILITY")
print("=" * 75)


print("\nExpected checkpoint inputs:")

for name, specification in config["input_features"].items():

    print(
        name,
        "->",
        specification["shape"]
    )


print("\nExpected outputs:")

for name, specification in config["output_features"].items():

    print(
        name,
        "->",
        specification["shape"]
    )


# --------------------------------------------------
# Construct LIBERO environment
# --------------------------------------------------

suite = benchmark.get_benchmark_dict()[
    "libero_spatial"
]()

task = suite.get_task(0)

initial_states = suite.get_task_init_states(0)


env, instruction = get_libero_env(
    task,
    model_family="openvla",
    resolution=256,
)


try:

    env.reset()

    obs = env.set_init_state(
        initial_states[0]
    )


    dummy_action = get_libero_dummy_action(
        "openvla"
    )


    for _ in range(10):

        obs, _, _, _ = env.step(
            dummy_action
        )


    # ----------------------------------------------
    # Required raw camera observations
    # ----------------------------------------------

    camera_keys = {
        "observation.images.image":
            "agentview_image",

        "observation.images.image2":
            "robot0_eye_in_hand_image",
    }


    camera_results = {}


    print("\nCamera observations:")


    for model_key, libero_key in camera_keys.items():

        if libero_key not in obs:

            raise KeyError(
                f"Missing camera: {libero_key}"
            )


        image = np.asarray(
            obs[libero_key]
        )


        camera_results[model_key] = {
            "raw_libero_key":
                libero_key,

            "shape":
                list(image.shape),

            "dtype":
                str(image.dtype),

            "min":
                int(image.min()),

            "max":
                int(image.max()),
        }


        print("\n", model_key)

        print(
            json.dumps(
                camera_results[model_key],
                indent=2
            )
        )


        expected_shape = config[
            "input_features"
        ][model_key]["shape"]


        # Convert the expected CHW dimensions to HWC
        # solely to compare raw image dimensions.

        expected_hwc = [
            expected_shape[1],
            expected_shape[2],
            expected_shape[0],
        ]


        assert list(image.shape) == expected_hwc

        assert image.dtype == np.uint8


    # ----------------------------------------------
    # Raw robot-state components
    # ----------------------------------------------

    state_keys = [
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
        "robot0_joint_pos",
    ]


    state_results = {}


    print("\nRobot-state observations:")


    for key in state_keys:

        if key not in obs:

            raise KeyError(
                f"Missing state component: {key}"
            )


        value = np.asarray(
            obs[key]
        )


        state_results[key] = {
            "shape":
                list(value.shape),

            "dtype":
                str(value.dtype),

            "values":
                value.tolist(),
        }


        print("\n", key)

        print(
            json.dumps(
                state_results[key],
                indent=2
            )
        )


    # ----------------------------------------------
    # Basic validation
    # ----------------------------------------------

    assert np.asarray(
        obs["robot0_eef_pos"]
    ).shape == (3,)


    assert np.asarray(
        obs["robot0_eef_quat"]
    ).shape == (4,)


    assert (
        config["input_features"][
            "observation.state"
        ]["shape"]
        == [8]
    )


    assert (
        config["output_features"][
            "action"
        ]["shape"]
        == [7]
    )


    # Do not construct the final state vector yet.
    #
    # The exact quaternion -> orientation representation
    # and any normalization must match LeRobot's
    # pinned implementation.


    # ----------------------------------------------
    # Save report
    # ----------------------------------------------

    report = {
        "checkpoint_revision":
            "6721902bc4d61e50a3bfdb11dfb4cb626f05d102",

        "task_suite":
            "libero_spatial",

        "task_id":
            0,

        "init_state_id":
            0,

        "instruction":
            instruction,

        "expected_input_features":
            config["input_features"],

        "expected_output_features":
            config["output_features"],

        "camera_observations":
            camera_results,

        "raw_state_components":
            state_results,

        "preprocessor_top_level_keys":
            sorted(
                preprocessor.keys()
            ),

        "postprocessor_top_level_keys":
            sorted(
                postprocessor.keys()
            ),

        "final_state_vector_constructed":
            False,

        "model_loaded":
            False,

        "camera_shape_checks_passed":
            True,
    }


    output_path = (
        OUTPUT_DIR
        / "smolvla_observation_contract.json"
    )


    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2
        )


    print("\n" + "=" * 75)

    print("OBSERVATION INSPECTION COMPLETE")

    print("Camera shapes verified.")

    print("Robot-state components inspected.")

    print("Final state conversion remains to be verified.")

    print("\nSaved:", output_path)

    print("=" * 75)


finally:

    env.close()
