import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


# ==============================================================
# Configuration
# ==============================================================

SUITE_NAME = "libero_spatial"
TASK_ID = 0
INIT_STATE_ID = 0

IMAGE_SIZE = 256
FPS = 20

OUTPUT_DIR = Path.home() / "msc_thesis/project/outputs/day02"
VIDEO_PATH = OUTPUT_DIR / "first_rollout.mp4"
TRAJECTORY_PATH = OUTPUT_DIR / "first_rollout_trajectory.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================
# Load task
# ==============================================================

benchmark_dict = benchmark.get_benchmark_dict()

task_suite = benchmark_dict[SUITE_NAME]()
task = task_suite.get_task(TASK_ID)

bddl_file = os.path.join(
    get_libero_path("bddl_files"),
    task.problem_folder,
    task.bddl_file,
)

print("=" * 80)
print("DAY 2 - FIRST MULTI-STEP LIBERO ROLLOUT")
print("=" * 80)

print("\nInstruction:")
print(task.language)


# ==============================================================
# Create environment
# ==============================================================

env = OffScreenRenderEnv(
    bddl_file_name=bddl_file,
    camera_heights=IMAGE_SIZE,
    camera_widths=IMAGE_SIZE,
)

env.seed(0)

init_states = task_suite.get_task_init_states(TASK_ID)

env.reset()
obs = env.set_init_state(init_states[INIT_STATE_ID])


# ==============================================================
# Action sequence
# ==============================================================

# Each phase is deliberately small and safe.
#
# Action format:
# [dx, dy, dz, dRx, dRy, dRz, gripper]

phases = [
    ("settle",       np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.float32), 10),

    ("move_+x",      np.array([0.15, 0, 0, 0, 0, 0, 0], dtype=np.float32), 10),
    ("move_-x",      np.array([-0.15, 0, 0, 0, 0, 0, 0], dtype=np.float32), 10),

    ("move_+y",      np.array([0, 0.15, 0, 0, 0, 0, 0], dtype=np.float32), 10),
    ("move_-y",      np.array([0, -0.15, 0, 0, 0, 0, 0], dtype=np.float32), 10),

    ("move_+z",      np.array([0, 0, 0.15, 0, 0, 0, 0], dtype=np.float32), 8),
    ("move_-z",      np.array([0, 0, -0.15, 0, 0, 0, 0], dtype=np.float32), 8),

    ("close_gripper", np.array([0, 0, 0, 0, 0, 0, 0.5], dtype=np.float32), 8),
    ("open_gripper",  np.array([0, 0, 0, 0, 0, 0, -0.5], dtype=np.float32), 8),
]


frames = []
trajectory = []

step_id = 0


# ==============================================================
# Rollout
# ==============================================================

for phase_name, action, n_steps in phases:

    print(f"\nPhase: {phase_name}")
    print("Action:", action)
    print("Steps :", n_steps)

    for local_step in range(n_steps):

        obs, reward, done, info = env.step(action)

        # Robosuite image must be flipped vertically for normal viewing.
        frame = np.flipud(obs["agentview_image"]).copy()

        frames.append(frame)

        eef_pos = np.asarray(obs["robot0_eef_pos"])
        gripper = np.asarray(obs["robot0_gripper_qpos"])

        trajectory.append([
            step_id,
            phase_name,

            action[0],
            action[1],
            action[2],
            action[3],
            action[4],
            action[5],
            action[6],

            eef_pos[0],
            eef_pos[1],
            eef_pos[2],

            gripper[0],
            gripper[1],

            float(reward),
            int(done),
        ])

        step_id += 1


# ==============================================================
# Save video
# ==============================================================

imageio.mimsave(
    VIDEO_PATH,
    frames,
    fps=FPS,
)

print("\nSaved video:")
print(VIDEO_PATH)


# ==============================================================
# Save trajectory
# ==============================================================

header = (
    "step,phase,"
    "action_x,action_y,action_z,"
    "action_rx,action_ry,action_rz,action_gripper,"
    "eef_x,eef_y,eef_z,"
    "gripper_left,gripper_right,"
    "reward,done"
)

with open(TRAJECTORY_PATH, "w") as f:

    f.write(header + "\n")

    for row in trajectory:

        f.write(",".join(map(str, row)) + "\n")


print("\nSaved trajectory:")
print(TRAJECTORY_PATH)


# ==============================================================
# Final summary
# ==============================================================

print("\nNumber of recorded frames:", len(frames))

print("\nFinal end-effector position:")
print(obs["robot0_eef_pos"])

print("\nFinal gripper state:")
print(obs["robot0_gripper_qpos"])

print("\nTask success:")
print(env.check_success())


env.close()

print("\n" + "=" * 80)
print("FIRST ROLLOUT COMPLETE")
print("=" * 80)