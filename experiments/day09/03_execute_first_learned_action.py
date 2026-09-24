"""
Day 9: Execute the first genuine learned SmolVLA action in LIBERO.

This experiment:
1. Reconstructs the exact Day-8 LIBERO state.
2. Verifies both camera hashes against the observation
   actually used for SmolVLA inference.
3. Reads the genuine learned action from the Day-8 report.
4. Clips only to the simulator's actual action_spec.
5. Executes exactly one learned action.
6. Measures the resulting physical state change.

No new model inference occurs in this script.
"""

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


os.environ.setdefault("MUJOCO_GL", "egl")


HOME = Path.home()
PROJECT = HOME / "msc_thesis/project"
OPENVLA = HOME / "msc_thesis/third_party/openvla"

OUTPUT = PROJECT / "outputs/day09"

OUTPUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(OPENVLA))


from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_env,
    get_libero_dummy_action,
)


# ============================================================
# Configuration
# ============================================================

SUITE_NAME = "libero_spatial"
TASK_ID = 0
INIT_STATE_ID = 0
SEED = 7
WARMUP_STEPS = 10
RESOLUTION = 256


DAY8_INFERENCE = (
    PROJECT
    / "outputs/day08"
    / "first_smolvla_inference_report.json"
)

DAY8_OBSERVATION = (
    PROJECT
    / "outputs/day08"
    / "libero_observation_export_report.json"
)

OUTPUT_REPORT = (
    OUTPUT
    / "first_learned_action_execution.json"
)


# ============================================================
# Utilities
# ============================================================

def sha256_image(image):

    image = np.ascontiguousarray(image)

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def as_float_array(value):

    array = np.asarray(
        value,
        dtype=np.float64,
    )

    assert np.all(np.isfinite(array))

    return array


# ============================================================
# Load Day-8 evidence
# ============================================================

print("=" * 78)
print("DAY 9: FIRST GENUINE LEARNED ACTION EXECUTION")
print("=" * 78)


with open(
    DAY8_INFERENCE,
    "r",
    encoding="utf-8",
) as f:

    inference_report = json.load(f)


with open(
    DAY8_OBSERVATION,
    "r",
    encoding="utf-8",
) as f:

    observation_report = json.load(f)


assert inference_report["model_loaded"] is True
assert inference_report["inference_executed"] is True


raw_action = np.asarray(
    inference_report["predicted_action"],
    dtype=np.float64,
)


assert raw_action.shape == (7,)
assert np.all(np.isfinite(raw_action))


expected_agent_hash = (
    observation_report["agentview_sha256"]
)

expected_wrist_hash = (
    observation_report["wrist_sha256"]
)


print("\nRaw learned action:")

print(raw_action.tolist())


# ============================================================
# Reconstruct exact LIBERO state
# ============================================================

suite = benchmark.get_benchmark_dict()[
    SUITE_NAME
]()

task = suite.get_task(
    TASK_ID
)

initial_states = suite.get_task_init_states(
    TASK_ID
)


env, instruction = get_libero_env(
    task,
    model_family="openvla",
    resolution=RESOLUTION,
)


try:

    env.seed(SEED)

    env.reset()

    obs = env.set_init_state(
        initial_states[INIT_STATE_ID]
    )


    dummy_action = np.asarray(
        get_libero_dummy_action(
            "openvla"
        ),
        dtype=np.float64,
    )


    for _ in range(WARMUP_STEPS):

        obs, _, _, _ = env.step(
            dummy_action
        )


    # ========================================================
    # Verify exact observation used for Day-8 inference
    # ========================================================

    agentview = np.asarray(
        obs["agentview_image"]
    )

    wrist = np.asarray(
        obs["robot0_eye_in_hand_image"]
    )


    current_agent_hash = sha256_image(
        agentview
    )

    current_wrist_hash = sha256_image(
        wrist
    )


    print("\nObservation reproducibility check:")

    print(
        "Agent-view expected:",
        expected_agent_hash,
    )

    print(
        "Agent-view current: ",
        current_agent_hash,
    )

    print(
        "Wrist expected:",
        expected_wrist_hash,
    )

    print(
        "Wrist current: ",
        current_wrist_hash,
    )


    agent_match = (
        current_agent_hash
        == expected_agent_hash
    )

    wrist_match = (
        current_wrist_hash
        == expected_wrist_hash
    )


    print(
        "\nAgent-view exact match:",
        agent_match,
    )

    print(
        "Wrist exact match:",
        wrist_match,
    )


    if not (
        agent_match
        and wrist_match
    ):

        raise RuntimeError(
            "The reconstructed simulator observation "
            "does not exactly match the observation "
            "used for Day-8 SmolVLA inference. "
            "Learned action execution cancelled."
        )


    # ========================================================
    # Obtain actual simulator bounds
    # ========================================================

    inner_env = env.env

    action_low, action_high = (
        inner_env.action_spec
    )


    action_low = np.asarray(
        action_low,
        dtype=np.float64,
    )

    action_high = np.asarray(
        action_high,
        dtype=np.float64,
    )


    assert action_low.shape == (7,)
    assert action_high.shape == (7,)


    executed_action = np.clip(
        raw_action,
        action_low,
        action_high,
    )


    clipping_delta = (
        executed_action
        - raw_action
    )


    print("\nExecuted environment action:")

    print(
        executed_action.tolist()
    )


    print("\nClipping delta:")

    print(
        clipping_delta.tolist()
    )


    # ========================================================
    # Record physical state before execution
    # ========================================================

    eef_before = as_float_array(
        obs["robot0_eef_pos"]
    )


    quat_before = as_float_array(
        obs["robot0_eef_quat"]
    )


    gripper_before = as_float_array(
        obs["robot0_gripper_qpos"]
    )


    print("\nEEF before:")

    print(
        eef_before.tolist()
    )


    # ========================================================
    # Execute exactly one learned action
    # ========================================================

    print(
        "\nExecuting exactly ONE learned action..."
    )


    next_obs, reward, done, info = env.step(
        executed_action
    )


    # ========================================================
    # Measure physical response
    # ========================================================

    eef_after = as_float_array(
        next_obs["robot0_eef_pos"]
    )


    quat_after = as_float_array(
        next_obs["robot0_eef_quat"]
    )


    gripper_after = as_float_array(
        next_obs["robot0_gripper_qpos"]
    )


    eef_delta = (
        eef_after - eef_before
    )


    eef_delta_l2 = float(
        np.linalg.norm(
            eef_delta
        )
    )


    gripper_delta = (
        gripper_after
        - gripper_before
    )


    print("\nEEF after:")

    print(
        eef_after.tolist()
    )


    print("\nEEF delta:")

    print(
        eef_delta.tolist()
    )


    print(
        "\nEEF delta L2:",
        eef_delta_l2,
    )


    print("\nGripper before:")

    print(
        gripper_before.tolist()
    )


    print("\nGripper after:")

    print(
        gripper_after.tolist()
    )


    print("\nReward:")

    print(float(reward))


    print("\nTask success / done:")

    print(bool(done))


    print("\nInfo:")

    print(repr(info))


    # ========================================================
    # Save experiment
    # ========================================================

    report = {
        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "suite":
            SUITE_NAME,

        "task_id":
            TASK_ID,

        "init_state_id":
            INIT_STATE_ID,

        "seed":
            SEED,

        "warmup_steps":
            WARMUP_STEPS,

        "instruction":
            instruction,

        "day8_inference_report":
            str(DAY8_INFERENCE),

        "day8_observation_report":
            str(DAY8_OBSERVATION),

        "agentview_expected_sha256":
            expected_agent_hash,

        "agentview_current_sha256":
            current_agent_hash,

        "agentview_exact_match":
            agent_match,

        "wrist_expected_sha256":
            expected_wrist_hash,

        "wrist_current_sha256":
            current_wrist_hash,

        "wrist_exact_match":
            wrist_match,

        "action_low":
            action_low.tolist(),

        "action_high":
            action_high.tolist(),

        "raw_model_action":
            raw_action.tolist(),

        "executed_environment_action":
            executed_action.tolist(),

        "action_clipping_delta":
            clipping_delta.tolist(),

        "action_was_clipped":
            bool(
                np.any(
                    clipping_delta != 0
                )
            ),

        "eef_before":
            eef_before.tolist(),

        "eef_after":
            eef_after.tolist(),

        "eef_delta":
            eef_delta.tolist(),

        "eef_delta_l2":
            eef_delta_l2,

        "quaternion_before":
            quat_before.tolist(),

        "quaternion_after":
            quat_after.tolist(),

        "gripper_before":
            gripper_before.tolist(),

        "gripper_after":
            gripper_after.tolist(),

        "gripper_delta":
            gripper_delta.tolist(),

        "reward":
            float(reward),

        "task_success":
            bool(done),

        "learned_actions_executed":
            1,

        "closed_loop_rollout":
            False,

        "new_model_inference_performed":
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


    print(
        "\nReport saved:"
    )

    print(OUTPUT_REPORT)


    print("\n" + "=" * 78)

    print(
        "FIRST LEARNED ACTION EXECUTION: PASS"
    )

    print(
        "One genuine learned action was "
        "executed in LIBERO."
    )

    print("=" * 78)


finally:

    env.close()
