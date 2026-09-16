import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


SUITE_NAME = "libero_spatial"
TASK_ID = 0
INIT_STATE_ID = 0
IMAGE_SIZE = 256

OUTPUT_DIR = Path.home() / "msc_thesis/project/outputs/day02"
FRAME_DIR = OUTPUT_DIR / "frames"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR.mkdir(parents=True, exist_ok=True)


def save_image(path, image):
    imageio.imwrite(path, image)
    print("Saved:", path)


print("=" * 80)
print("DAY 2 - STAGE 5: VISUALIZE LIBERO TASK")
print("=" * 80)

# --------------------------------------------------------------
# Load task
# --------------------------------------------------------------

benchmark_dict = benchmark.get_benchmark_dict()
task_suite = benchmark_dict[SUITE_NAME]()
task = task_suite.get_task(TASK_ID)

bddl_file = os.path.join(
    get_libero_path("bddl_files"),
    task.problem_folder,
    task.bddl_file,
)

print("\nInstruction:")
print(task.language)

# --------------------------------------------------------------
# Create environment
# --------------------------------------------------------------

env = OffScreenRenderEnv(
    bddl_file_name=bddl_file,
    camera_heights=IMAGE_SIZE,
    camera_widths=IMAGE_SIZE,
)

env.seed(0)

init_states = task_suite.get_task_init_states(TASK_ID)

env.reset()
obs = env.set_init_state(init_states[INIT_STATE_ID])

# Let controller / physics settle
zero_action = np.zeros(7, dtype=np.float32)

for _ in range(10):
    obs, _, _, _ = env.step(zero_action)

# --------------------------------------------------------------
# Extract images
# --------------------------------------------------------------

agentview_raw = obs["agentview_image"]
eye_raw = obs["robot0_eye_in_hand_image"]

print("\nAgentview shape :", agentview_raw.shape)
print("Eye-hand shape  :", eye_raw.shape)

# Robosuite image arrays may use a vertically inverted convention
# relative to normal image display, so save both versions once.
agentview_flipped = np.flipud(agentview_raw)
eye_flipped = np.flipud(eye_raw)

save_image(
    FRAME_DIR / "task0_agentview_raw.png",
    agentview_raw,
)

save_image(
    FRAME_DIR / "task0_agentview_flipped.png",
    agentview_flipped,
)

save_image(
    FRAME_DIR / "task0_eye_in_hand_raw.png",
    eye_raw,
)

save_image(
    FRAME_DIR / "task0_eye_in_hand_flipped.png",
    eye_flipped,
)

# --------------------------------------------------------------
# Print important ground-truth positions for later comparison
# --------------------------------------------------------------

print("\nGround-truth object positions")

for key in [
    "akita_black_bowl_1_pos",
    "akita_black_bowl_2_pos",
    "glazed_rim_porcelain_ramekin_1_pos",
    "plate_1_pos",
]:
    print(f"{key:38s}: {obs[key]}")

env.close()

print("\n" + "=" * 80)
print("SCENE RENDERING COMPLETE")
print("=" * 80)