"""
Day 3 - Inspect OpenVLA Inputs for LIBERO

This script reproduces the official OpenVLA LIBERO image preprocessing
without loading the 7B model.

We compare:

1. Raw LIBERO agent-view image
2. Human-upright image
3. 180-degree rotated image used by official OpenVLA preprocessing
4. Official 224x224 resized OpenVLA image
5. Optional center-cropped OpenVLA image

We also print the exact standard OpenVLA language prompt.
"""

import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import tensorflow as tf
from PIL import Image


# ==============================================================
# Paths
# ==============================================================

os.environ.setdefault("MUJOCO_GL", "egl")

HOME = Path.home()

PROJECT_ROOT = HOME / "msc_thesis/project"
OPENVLA_ROOT = HOME / "msc_thesis/third_party/openvla"

OUTPUT_DIR = PROJECT_ROOT / "outputs/day03/openvla_inputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Allow importing official OpenVLA experiment utilities.
sys.path.insert(0, str(OPENVLA_ROOT))


# ==============================================================
# Imports after setting paths / EGL
# ==============================================================

from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
)

from experiments.robot.openvla_utils import crop_and_resize


# ==============================================================
# Configuration
# ==============================================================

SUITE_NAME = "libero_spatial"
TASK_ID = 0
INIT_STATE_ID = 0

LIBERO_RESOLUTION = 256
OPENVLA_RESOLUTION = 224
NUM_WAIT_STEPS = 10


# ==============================================================
# Load task
# ==============================================================

print("=" * 80)
print("DAY 3 - OPENVLA INPUT PIPELINE")
print("=" * 80)

benchmark_dict = benchmark.get_benchmark_dict()

task_suite = benchmark_dict[SUITE_NAME]()
task = task_suite.get_task(TASK_ID)

env, task_description = get_libero_env(
    task,
    model_family="openvla",
    resolution=LIBERO_RESOLUTION,
)

print("\nTask suite:")
print(SUITE_NAME)

print("\nTask ID:")
print(TASK_ID)

print("\nLanguage instruction:")
print(task_description)


# ==============================================================
# Load deterministic benchmark state
# ==============================================================

initial_states = task_suite.get_task_init_states(TASK_ID)

env.reset()

obs = env.set_init_state(
    initial_states[INIT_STATE_ID]
)


# ==============================================================
# Official LIBERO stabilization
# ==============================================================

dummy_action = get_libero_dummy_action("openvla")

print("\nOfficial dummy action:")
print(dummy_action)

for _ in range(NUM_WAIT_STEPS):

    obs, reward, done, info = env.step(
        dummy_action
    )


# ==============================================================
# 1. Raw LIBERO image
# ==============================================================

raw_image = obs["agentview_image"].copy()

raw_path = OUTPUT_DIR / "01_libero_raw.png"

imageio.imwrite(
    raw_path,
    raw_image,
)


# ==============================================================
# 2. Human-view image
# ==============================================================

# Yesterday we established that vertical flipping gives us
# the natural upright image for human viewing.

human_upright = np.flipud(
    raw_image
).copy()

human_path = OUTPUT_DIR / "02_human_upright.png"

imageio.imwrite(
    human_path,
    human_upright,
)


# ==============================================================
# 3. OpenVLA rotation before resizing
# ==============================================================

# Official OpenVLA LIBERO preprocessing:
#
# img[::-1, ::-1]
#
# This reverses both image axes -> 180 degree rotation.

openvla_rotated = raw_image[
    ::-1,
    ::-1
].copy()

rotated_path = OUTPUT_DIR / "03_openvla_rotated_180.png"

imageio.imwrite(
    rotated_path,
    openvla_rotated,
)


# ==============================================================
# 4. Official OpenVLA resized image
# ==============================================================

openvla_image = get_libero_image(
    obs,
    OPENVLA_RESOLUTION,
)

openvla_path = OUTPUT_DIR / "04_openvla_224.png"

imageio.imwrite(
    openvla_path,
    openvla_image,
)


# ==============================================================
# 5. Center crop used for image-augmentation checkpoints
# ==============================================================

tf_image = tf.convert_to_tensor(
    openvla_image
)

original_dtype = tf_image.dtype

tf_image = tf.image.convert_image_dtype(
    tf_image,
    tf.float32,
)

center_cropped = crop_and_resize(
    tf_image,
    crop_scale=0.9,
    batch_size=1,
)

center_cropped = tf.clip_by_value(
    center_cropped,
    0,
    1,
)

center_cropped = tf.image.convert_image_dtype(
    center_cropped,
    original_dtype,
    saturate=True,
)

center_cropped = center_cropped.numpy()

center_crop_path = (
    OUTPUT_DIR
    / "05_openvla_224_center_crop_0p9.png"
)

imageio.imwrite(
    center_crop_path,
    center_cropped,
)


# ==============================================================
# Language prompt
# ==============================================================

standard_prompt = (
    "In: What action should the robot take to "
    f"{task_description.lower()}?\n"
    "Out:"
)

print("\nStandard OpenVLA prompt:")
print("-" * 80)
print(standard_prompt)
print("-" * 80)


# ==============================================================
# Image statistics
# ==============================================================

def describe_image(name, image):

    print(f"\n{name}")
    print("  shape :", image.shape)
    print("  dtype :", image.dtype)
    print("  min   :", image.min())
    print("  max   :", image.max())
    print("  mean  :", float(image.mean()))


describe_image(
    "Raw LIBERO image",
    raw_image,
)

describe_image(
    "Human upright image",
    human_upright,
)

describe_image(
    "OpenVLA rotated image",
    openvla_rotated,
)

describe_image(
    "Official OpenVLA resized image",
    openvla_image,
)

describe_image(
    "OpenVLA center-cropped image",
    center_cropped,
)


# ==============================================================
# Save textual summary
# ==============================================================

summary_path = (
    OUTPUT_DIR / "input_pipeline_summary.txt"
)

with open(summary_path, "w") as f:

    f.write(
        "OpenVLA LIBERO Input Pipeline\n"
    )

    f.write("=" * 80 + "\n\n")

    f.write(
        f"Task suite: {SUITE_NAME}\n"
    )

    f.write(
        f"Task ID: {TASK_ID}\n"
    )

    f.write(
        f"Instruction: {task_description}\n\n"
    )

    f.write(
        "Standard OpenVLA prompt:\n"
    )

    f.write(
        standard_prompt + "\n\n"
    )

    f.write(
        f"Raw LIBERO shape: "
        f"{raw_image.shape}\n"
    )

    f.write(
        f"OpenVLA model image shape: "
        f"{openvla_image.shape}\n"
    )

    f.write(
        "Official LIBERO OpenVLA transform: "
        "180-degree rotation -> JPEG round-trip "
        "-> Lanczos resize to 224x224.\n"
    )

    f.write(
        "Optional image-augmentation evaluation: "
        "center crop with area scale 0.9, "
        "then resize to 224x224.\n"
    )


# ==============================================================
# Finish
# ==============================================================

env.close()

print("\nSaved files:")
print(raw_path)
print(human_path)
print(rotated_path)
print(openvla_path)
print(center_crop_path)
print(summary_path)

print("\n" + "=" * 80)
print("OPENVLA INPUT PIPELINE INSPECTION COMPLETE")
print("=" * 80)
