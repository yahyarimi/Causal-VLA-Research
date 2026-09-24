"""
Day 9: Fixed-noise control experiment for SmolVLA.

Conditions
----------
A1: initial observation + fixed noise
A2: identical initial observation + identical fixed noise

B:
    initial observation + different noise

C:
    changed observation + same fixed noise used for A

Purpose
-------
Separate action variation caused by changing observations
from variation caused by flow-matching sampling noise.

No simulator action is executed.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig

from lerobot.envs import (
    make_env_pre_post_processors,
    preprocess_observation,
)

from lerobot.envs.configs import LiberoEnv

from lerobot.policies.factory import (
    make_pre_post_processors,
)

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)


# ============================================================
# Paths
# ============================================================

HOME = Path.home()

PROJECT = HOME / "msc_thesis/project"

CHECKPOINT = (
    HOME
    / "msc_thesis/checkpoints/smolvla_libero"
)

BACKBONE = (
    HOME
    / "msc_thesis/checkpoints/smolvlm_backbone_assets"
)

RUNTIME = (
    HOME
    / "msc_thesis/checkpoints/smolvla_cpu_processors"
)

ROLLOUT_DIR = (
    PROJECT
    / "outputs/day09/short_closed_loop"
)

OBS_INITIAL = (
    ROLLOUT_DIR
    / "step_000_observation.npz"
)

OBS_CHANGED = (
    ROLLOUT_DIR
    / "step_001_observation.npz"
)

OUTPUT = (
    PROJECT
    / "outputs/day09"
)

REPORT_PATH = (
    OUTPUT
    / "fixed_noise_control_test.json"
)


# ============================================================
# Configuration
# ============================================================

FIXED_NOISE_SEED = 20260924
ALTERNATE_NOISE_SEED = 20260925


torch.set_num_threads(4)


print("=" * 78)
print("DAY 9: SMOLVLA FIXED-NOISE CONTROL TEST")
print("=" * 78)


# ============================================================
# Load policy configuration
# ============================================================

config = PreTrainedConfig.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
)

config.device = "cpu"

config.load_vlm_weights = False

config.vlm_model_name = str(
    BACKBONE
)


print("\nPolicy configuration:")

print(
    "chunk_size:",
    config.chunk_size,
)

print(
    "n_action_steps:",
    config.n_action_steps,
)

print(
    "max_action_dim:",
    config.max_action_dim,
)

print(
    "num_steps:",
    config.num_steps,
)


# ============================================================
# Processors
# ============================================================

env_config = LiberoEnv(
    task="libero_spatial",
    observation_height=256,
    observation_width=256,
)


env_preprocessor, _ = (
    make_env_pre_post_processors(
        env_config,
        config,
    )
)


preprocessor, postprocessor = (
    make_pre_post_processors(
        config,
        pretrained_path=str(RUNTIME),
    )
)


# ============================================================
# Model
# ============================================================

print("\nLoading pretrained SmolVLA...")


load_start = time.perf_counter()


model = SmolVLAPolicy.from_pretrained(
    str(CHECKPOINT),
    config=config,
    local_files_only=True,
    strict=True,
)


model.eval()


loading_seconds = (
    time.perf_counter()
    - load_start
)


print(
    "Model loading seconds:",
    loading_seconds,
)


# ============================================================
# Observation conversion
# ============================================================

def load_batch(path):

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        agentview = data[
            "agentview_image"
        ].copy()

        wrist = data[
            "wrist_image"
        ].copy()

        position = data[
            "eef_position"
        ].copy()

        quaternion = data[
            "eef_quaternion"
        ].copy()

        gripper = data[
            "gripper_qpos"
        ].copy()

        instruction = str(
            data[
                "task_instruction"
            ].item()
        )


    raw = {
        "pixels": {
            "image":
                agentview,

            "image2":
                wrist,
        },

        "robot_state": {
            "eef": {
                "pos":
                    position[None, :],

                "quat":
                    quaternion[None, :],
            },

            "gripper": {
                "qpos":
                    gripper[None, :],
            },
        },
    }


    observation = preprocess_observation(
        raw
    )


    observation["task"] = [
        instruction
    ]


    observation = env_preprocessor(
        observation
    )


    batch = preprocessor(
        observation
    )


    return batch


print("\nPreparing observations...")


batch_initial = load_batch(
    OBS_INITIAL
)

batch_changed = load_batch(
    OBS_CHANGED
)


state = batch_initial[
    "observation.state"
]


print(
    "Initial normalized state shape:",
    tuple(state.shape),
)


# ============================================================
# Explicit noise generation
# ============================================================

noise_shape = (
    state.shape[0],
    config.chunk_size,
    config.max_action_dim,
)


print(
    "\nRequired flow-matching noise shape:",
    noise_shape,
)


torch.manual_seed(
    FIXED_NOISE_SEED
)


fixed_noise = model.model.sample_noise(
    noise_shape,
    state.device,
)


torch.manual_seed(
    ALTERNATE_NOISE_SEED
)


alternate_noise = model.model.sample_noise(
    noise_shape,
    state.device,
)


print(
    "Fixed noise shape:",
    tuple(
        fixed_noise.shape
    ),
)

print(
    "Fixed noise dtype:",
    fixed_noise.dtype,
)

print(
    "Fixed noise device:",
    fixed_noise.device,
)


# ============================================================
# Prediction helper
# ============================================================

def predict(batch, noise):

    # Clear action / observation queues before
    # every controlled condition.
    model.reset()


    start = time.perf_counter()


    with torch.inference_mode():

        with torch.autocast(
            device_type="cpu",
            dtype=torch.bfloat16,
        ):

            normalized = (
                model.select_action(
                    batch,
                    noise=noise.clone(),
                )
            )


    elapsed = (
        time.perf_counter()
        - start
    )


    normalized = (
        normalized
        .float()
    )


    action = postprocessor(
        normalized
    )


    action = (
        action
        .detach()
        .cpu()
        .float()
        .numpy()
        .reshape(-1)
    )


    assert action.shape == (7,)

    assert np.all(
        np.isfinite(action)
    )


    return (
        action,
        normalized
        .detach()
        .cpu()
        .reshape(-1)
        .numpy(),
        elapsed,
    )


# ============================================================
# Condition A1
# same observation + fixed noise
# ============================================================

print(
    "\nRunning condition A1:"
)

print(
    "same initial observation + fixed noise"
)


a1, a1_norm, t_a1 = predict(
    batch_initial,
    fixed_noise,
)


# ============================================================
# Condition A2
# exactly same observation + exactly same noise
# ============================================================

print(
    "\nRunning condition A2:"
)

print(
    "same initial observation + same fixed noise"
)


a2, a2_norm, t_a2 = predict(
    batch_initial,
    fixed_noise,
)


# ============================================================
# Condition B
# same observation + different noise
# ============================================================

print(
    "\nRunning condition B:"
)

print(
    "same initial observation + alternate noise"
)


b, b_norm, t_b = predict(
    batch_initial,
    alternate_noise,
)


# ============================================================
# Condition C
# changed observation + same fixed noise
# ============================================================

print(
    "\nRunning condition C:"
)

print(
    "changed observation + fixed noise"
)


c, c_norm, t_c = predict(
    batch_changed,
    fixed_noise,
)


# ============================================================
# Metrics
# ============================================================

def metrics(reference, comparison):

    difference = (
        comparison
        - reference
    )


    return {
        "difference":
            difference.tolist(),

        "action_l2":
            float(
                np.linalg.norm(
                    difference
                )
            ),

        "translation_l2":
            float(
                np.linalg.norm(
                    difference[:3]
                )
            ),

        "rotation_l2":
            float(
                np.linalg.norm(
                    difference[3:6]
                )
            ),

        "gripper_abs_difference":
            float(
                abs(
                    difference[6]
                )
            ),

        "max_abs_difference":
            float(
                np.max(
                    np.abs(
                        difference
                    )
                )
            ),
    }


same_obs_same_noise = metrics(
    a1,
    a2,
)


same_obs_different_noise = metrics(
    a1,
    b,
)


different_obs_same_noise = metrics(
    a1,
    c,
)


exact_repeat = bool(
    np.array_equal(
        a1,
        a2,
    )
)


close_repeat = bool(
    np.allclose(
        a1,
        a2,
        atol=1e-7,
        rtol=0.0,
    )
)


# ============================================================
# Console output
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "CONTROLLED ACTION RESULTS"
)

print("=" * 78)


print(
    "\nA1:",
    a1.tolist(),
)

print(
    "A2:",
    a2.tolist(),
)

print(
    "B :",
    b.tolist(),
)

print(
    "C :",
    c.tolist(),
)


print(
    "\nA1 vs A2 "
    "(same observation, same noise):"
)

print(
    json.dumps(
        same_obs_same_noise,
        indent=2,
    )
)


print(
    "\nA1 vs B "
    "(same observation, different noise):"
)

print(
    json.dumps(
        same_obs_different_noise,
        indent=2,
    )
)


print(
    "\nA1 vs C "
    "(different observation, same noise):"
)

print(
    json.dumps(
        different_obs_same_noise,
        indent=2,
    )
)


print(
    "\nExact repeat:",
    exact_repeat,
)

print(
    "Repeat within 1e-7:",
    close_repeat,
)


# ============================================================
# Save report
# ============================================================

report = {
    "fixed_noise_seed":
        FIXED_NOISE_SEED,

    "alternate_noise_seed":
        ALTERNATE_NOISE_SEED,

    "noise_shape":
        list(
            noise_shape
        ),

    "chunk_size":
        int(
            config.chunk_size
        ),

    "n_action_steps":
        int(
            config.n_action_steps
        ),

    "max_action_dim":
        int(
            config.max_action_dim
        ),

    "num_flow_steps":
        int(
            config.num_steps
        ),

    "initial_observation":
        str(
            OBS_INITIAL
        ),

    "changed_observation":
        str(
            OBS_CHANGED
        ),

    "model_loading_seconds":
        loading_seconds,

    "conditions": {
        "A1_same_obs_fixed_noise": {
            "action":
                a1.tolist(),

            "normalized_action":
                a1_norm.tolist(),

            "inference_seconds":
                t_a1,
        },

        "A2_same_obs_same_fixed_noise": {
            "action":
                a2.tolist(),

            "normalized_action":
                a2_norm.tolist(),

            "inference_seconds":
                t_a2,
        },

        "B_same_obs_different_noise": {
            "action":
                b.tolist(),

            "normalized_action":
                b_norm.tolist(),

            "inference_seconds":
                t_b,
        },

        "C_changed_obs_same_noise": {
            "action":
                c.tolist(),

            "normalized_action":
                c_norm.tolist(),

            "inference_seconds":
                t_c,
        },
    },

    "same_observation_same_noise":
        same_obs_same_noise,

    "same_observation_different_noise":
        same_obs_different_noise,

    "different_observation_same_noise":
        different_obs_same_noise,

    "exact_repeat":
        exact_repeat,

    "repeat_atol_1e7":
        close_repeat,

    "simulator_actions_executed":
        0,

    "causal_reasoning_test":
        False,
}


with open(
    REPORT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
    )


print(
    "\nReport saved:",
    REPORT_PATH,
)


print(
    "\n" + "=" * 78
)


if close_repeat:

    print(
        "FIXED-NOISE REPRODUCIBILITY: PASS"
    )

else:

    print(
        "FIXED-NOISE REPRODUCIBILITY: "
        "REQUIRES INVESTIGATION"
    )


print("=" * 78)
