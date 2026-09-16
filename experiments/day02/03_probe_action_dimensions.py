import os
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


SUITE_NAME = "libero_spatial"
TASK_ID = 0
INIT_STATE_ID = 0

ACTION_MAGNITUDE = 0.25
ACTION_STEPS = 5
SETTLE_STEPS = 5


def get_robot_state(obs):
    return {
        "eef_pos": np.array(obs["robot0_eef_pos"]).copy(),
        "eef_quat": np.array(obs["robot0_eef_quat"]).copy(),
        "gripper": np.array(obs["robot0_gripper_qpos"]).copy(),
    }


def print_state_change(before, after):
    print("  EEF position before :", before["eef_pos"])
    print("  EEF position after  :", after["eef_pos"])
    print("  Position delta      :", after["eef_pos"] - before["eef_pos"])

    print("  EEF quaternion before:", before["eef_quat"])
    print("  EEF quaternion after :", after["eef_quat"])
    print("  Quaternion delta     :", after["eef_quat"] - before["eef_quat"])

    print("  Gripper before      :", before["gripper"])
    print("  Gripper after       :", after["gripper"])
    print("  Gripper delta       :", after["gripper"] - before["gripper"])


print("=" * 80)
print("DAY 2 - STAGE 4: ACTION DIMENSION PROBING")
print("=" * 80)

# ------------------------------------------------------------------
# Load benchmark task
# ------------------------------------------------------------------

benchmark_dict = benchmark.get_benchmark_dict()
task_suite = benchmark_dict[SUITE_NAME]()
task = task_suite.get_task(TASK_ID)

bddl_file = os.path.join(
    get_libero_path("bddl_files"),
    task.problem_folder,
    task.bddl_file,
)

env = OffScreenRenderEnv(
    bddl_file_name=bddl_file,
    camera_heights=128,
    camera_widths=128,
)

env.seed(0)

init_states = task_suite.get_task_init_states(TASK_ID)
fixed_state = init_states[INIT_STATE_ID]


def reset_to_fixed_state():
    """Return simulator to exactly the same benchmark state."""

    env.reset()
    obs = env.set_init_state(fixed_state)

    # Allow physics/controller to settle before measurement.
    zero_action = np.zeros(7, dtype=np.float32)

    for _ in range(SETTLE_STEPS):
        obs, _, _, _ = env.step(zero_action)

    return obs


# ------------------------------------------------------------------
# First establish zero-action baseline
# ------------------------------------------------------------------

print("\n" + "=" * 80)
print("ZERO-ACTION BASELINE")
print("=" * 80)

obs = reset_to_fixed_state()
before = get_robot_state(obs)

zero_action = np.zeros(7, dtype=np.float32)

for _ in range(ACTION_STEPS):
    obs, _, _, _ = env.step(zero_action)

after = get_robot_state(obs)

print_state_change(before, after)


# ------------------------------------------------------------------
# Probe each action dimension independently
# ------------------------------------------------------------------

for dim in range(7):

    for sign in [+1, -1]:

        obs = reset_to_fixed_state()
        before = get_robot_state(obs)

        action = np.zeros(7, dtype=np.float32)
        action[dim] = sign * ACTION_MAGNITUDE

        print("\n" + "=" * 80)
        print(
            f"ACTION DIMENSION {dim} | "
            f"value = {action[dim]:+.2f}"
        )
        print("=" * 80)

        print("Action:", action)

        reward = None
        done = None

        for _ in range(ACTION_STEPS):
            obs, reward, done, info = env.step(action)

        after = get_robot_state(obs)

        print_state_change(before, after)

        print("  Reward              :", reward)
        print("  Done                :", done)

env.close()

print("\n" + "=" * 80)
print("ACTION DIMENSION PROBING COMPLETE")
print("=" * 80)