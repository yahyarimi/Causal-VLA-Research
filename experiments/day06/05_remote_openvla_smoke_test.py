"""
Day 6 - Remote OpenVLA -> LIBERO Smoke Test

Purpose
-------
Run one genuine OpenVLA inference step on LIBERO using suitable
high-memory GPU compute.

This script:

1. performs hardware / dependency checks
2. refuses unsafe low-VRAM execution
3. loads the model through the official pinned OpenVLA loader
4. validates dataset action-normalization statistics
5. reconstructs one deterministic LIBERO benchmark state
6. runs one genuine OpenVLA policy prediction
7. converts the action to the LIBERO convention
8. executes the action in simulation
9. saves complete provenance and results

Use --preflight-only locally to validate the execution plan WITHOUT
loading a checkpoint.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "day06"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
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
# Thesis policy imports
# ==============================================================

from src.policies.openvla_policy import (
    OfficialOpenVLAPredictor,
    OpenVLAPolicy,
    OpenVLAPolicyConfig,
)

from src.policies.vla_policy_interface import (
    PolicyInput,
)


# ==============================================================
# Operational VRAM safeguards
# ==============================================================

# These are conservative execution safeguards for this thesis runner.
# They are not claimed as universal OpenVLA hardware requirements.

MIN_VRAM_GIB = {
    "bf16": 20.0,
    "8bit": 12.0,
    "4bit": 8.0,
}


# ==============================================================
# Helpers
# ==============================================================

def package_version(name):
    try:
        return importlib.metadata.version(
            name
        )

    except importlib.metadata.PackageNotFoundError:
        return None


def git_commit(path):
    return subprocess.check_output(
        [
            "git",
            "-C",
            str(path),
            "rev-parse",
            "HEAD",
        ],
        text=True,
    ).strip()


def gibibytes(value):
    return float(
        value
        / (1024 ** 3)
    )


def image_sha256(image):
    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def set_reproducibility_seed(seed):
    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )


def execution_precision(args):

    if args.load_in_4bit:
        return "4bit"

    if args.load_in_8bit:
        return "8bit"

    return "bf16"


def inspect_hardware(args):

    precision = execution_precision(
        args
    )

    result = {
        "cuda_available":
            torch.cuda.is_available(),

        "torch_cuda_build":
            torch.version.cuda,

        "requested_precision":
            precision,

        "minimum_runner_vram_gib":
            MIN_VRAM_GIB[
                precision
            ],
    }


    if not torch.cuda.is_available():

        result.update(
            {
                "gpu_name":
                    None,

                "gpu_vram_gib":
                    0.0,

                "bf16_supported":
                    False,

                "hardware_eligible":
                    False,
            }
        )

        return result


    properties = (
        torch.cuda.get_device_properties(
            0
        )
    )


    gpu_vram_gib = gibibytes(
        properties.total_memory
    )


    result.update(
        {
            "gpu_name":
                properties.name,

            "gpu_vram_gib":
                gpu_vram_gib,

            "bf16_supported":
                bool(
                    torch.cuda.is_bf16_supported()
                ),

            "hardware_eligible":
                bool(
                    gpu_vram_gib
                    >=
                    MIN_VRAM_GIB[
                        precision
                    ]
                ),
        }
    )


    return result


def inspect_checkpoint(
    checkpoint,
):

    path = Path(
        checkpoint
    ).expanduser()


    is_local = (
        path.exists()
    )


    info = {
        "checkpoint":
            checkpoint,

        "is_local_path":
            is_local,

        "dataset_statistics_present":
            False,

        "dataset_statistics_path":
            None,
    }


    if is_local:

        stats_path = (
            path
            / "dataset_statistics.json"
        )


        info[
            "dataset_statistics_path"
        ] = str(
            stats_path
        )


        info[
            "dataset_statistics_present"
        ] = stats_path.is_file()


    return info


def resolve_unnorm_key(
    vla,
    requested_key,
):
    """
    Resolve the action-statistics key.

    The OpenVLA LIBERO evaluation may use either:

        libero_spatial

    or:

        libero_spatial_no_noops
    """

    norm_stats = getattr(
        vla,
        "norm_stats",
        None,
    )


    if norm_stats is None:

        raise RuntimeError(
            "Loaded VLA has no norm_stats. "
            "Action unnormalization cannot be "
            "validated for LIBERO."
        )


    available_keys = sorted(
        norm_stats.keys()
    )


    if requested_key in norm_stats:

        return (
            requested_key,
            available_keys,
        )


    fallback = (
        requested_key
        + "_no_noops"
    )


    if fallback in norm_stats:

        return (
            fallback,
            available_keys,
        )


    raise KeyError(
        "Neither requested unnorm key "
        f"'{requested_key}' nor fallback "
        f"'{fallback}' exists in model norm_stats. "
        f"Available keys: {available_keys}"
    )


def save_json(
    path,
    payload,
):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            payload,
            f,
            indent=2,
        )


# ==============================================================
# Arguments
# ==============================================================

parser = argparse.ArgumentParser()


parser.add_argument(
    "--checkpoint",
    required=True,
    help=(
        "Local checkpoint path or Hugging Face "
        "checkpoint identifier."
    ),
)


parser.add_argument(
    "--task-suite",
    default="libero_spatial",
)


parser.add_argument(
    "--task-id",
    type=int,
    default=0,
)


parser.add_argument(
    "--init-state-id",
    type=int,
    default=0,
)


parser.add_argument(
    "--seed",
    type=int,
    default=7,
)


parser.add_argument(
    "--wait-steps",
    type=int,
    default=10,
)


parser.add_argument(
    "--execute-steps",
    type=int,
    default=1,
)


parser.add_argument(
    "--load-in-8bit",
    action="store_true",
)


parser.add_argument(
    "--load-in-4bit",
    action="store_true",
)


parser.add_argument(
    "--center-crop",
    action=argparse.BooleanOptionalAction,
    default=True,
)


parser.add_argument(
    "--preflight-only",
    action="store_true",
    help=(
        "Inspect hardware/configuration only. "
        "Do not load checkpoint."
    ),
)


parser.add_argument(
    "--allow-low-vram",
    action="store_true",
    help=(
        "Override the runner VRAM safeguard. "
        "Not recommended."
    ),
)


args = parser.parse_args()


# ==============================================================
# Argument validation
# ==============================================================

if (
    args.load_in_8bit
    and
    args.load_in_4bit
):

    raise ValueError(
        "Choose either 8-bit or 4-bit loading, "
        "not both."
    )


if args.execute_steps < 1:

    raise ValueError(
        "--execute-steps must be >= 1."
    )


# ==============================================================
# Initial provenance
# ==============================================================

precision = execution_precision(
    args
)


hardware = inspect_hardware(
    args
)


checkpoint_info = inspect_checkpoint(
    args.checkpoint
)


provenance = {
    "timestamp_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "timestamp_system_local":
        datetime.now()
        .astimezone()
        .isoformat(),

    "experiment":
        "openvla_libero_remote_smoke_test",

    "checkpoint":
        checkpoint_info,

    "model_family":
        "openvla",

    "precision":
        precision,

    "load_in_8bit":
        args.load_in_8bit,

    "load_in_4bit":
        args.load_in_4bit,

    "center_crop":
        args.center_crop,

    "requested_unnorm_key":
        args.task_suite,

    "task_suite":
        args.task_suite,

    "task_id":
        args.task_id,

    "init_state_id":
        args.init_state_id,

    "seed":
        args.seed,

    "wait_steps":
        args.wait_steps,

    "execute_steps":
        args.execute_steps,

    "openvla_commit":
        git_commit(
            OPENVLA_ROOT
        ),

    "project_commit":
        git_commit(
            PROJECT_ROOT
        ),

    "packages": {
        "torch":
            package_version(
                "torch"
            ),

        "torchvision":
            package_version(
                "torchvision"
            ),

        "transformers":
            package_version(
                "transformers"
            ),

        "tokenizers":
            package_version(
                "tokenizers"
            ),

        "numpy":
            package_version(
                "numpy"
            ),

        "mujoco":
            package_version(
                "mujoco"
            ),

        "robosuite":
            package_version(
                "robosuite"
            ),

        "flash_attn":
            package_version(
                "flash-attn"
            ),

        "bitsandbytes":
            package_version(
                "bitsandbytes"
            ),
    },

    "hardware":
        hardware,

    "checkpoint_loaded":
        False,

    "inference_executed":
        False,
}


PREFLIGHT_PATH = (
    OUTPUT_DIR
    / "remote_openvla_preflight.json"
)


# ==============================================================
# Display preflight
# ==============================================================

print("=" * 80)
print("DAY 6 - REMOTE OPENVLA SMOKE TEST")
print("=" * 80)


print("\nCheckpoint:")
print(
    args.checkpoint
)


print("\nPrecision mode:")
print(
    precision
)


print("\nTask:")
print(
    args.task_suite,
    args.task_id,
)


print("\nInitial state:")
print(
    args.init_state_id
)


print("\nCenter crop:")
print(
    args.center_crop
)


print("\nHardware")
print("-" * 80)

print(
    json.dumps(
        hardware,
        indent=2,
    )
)


print("\nDependency snapshot")
print("-" * 80)

print(
    json.dumps(
        provenance[
            "packages"
        ],
        indent=2,
    )
)


save_json(
    PREFLIGHT_PATH,
    provenance,
)


print("\nSaved preflight:")
print(
    PREFLIGHT_PATH
)


# ==============================================================
# Preflight-only exit
# ==============================================================

if args.preflight_only:

    print(
        "\nPRE-FLIGHT ONLY: "
        "no checkpoint loaded."
    )

    if not hardware[
        "hardware_eligible"
    ]:

        print(
            "This machine is below the "
            "runner's conservative VRAM "
            "threshold for this precision mode."
        )

    print("\n" + "=" * 80)
    print("REMOTE RUNNER PREFLIGHT COMPLETE")
    print("=" * 80)

    raise SystemExit(0)


# ==============================================================
# Hardware safety gate
# ==============================================================

if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA GPU required for real "
        "OpenVLA inference."
    )


if (
    not hardware[
        "hardware_eligible"
    ]
    and
    not args.allow_low_vram
):

    raise RuntimeError(
        f"GPU has "
        f"{hardware['gpu_vram_gib']:.2f} GiB VRAM, "
        f"below this runner's conservative "
        f"{hardware['minimum_runner_vram_gib']:.2f} GiB "
        f"safeguard for {precision}. "
        f"Use suitable remote compute."
    )


if (
    precision == "bf16"
    and
    not hardware[
        "bf16_supported"
    ]
):

    raise RuntimeError(
        "BF16 requested but GPU reports "
        "no BF16 support."
    )


# ==============================================================
# FlashAttention dependency gate
# ==============================================================

if (
    provenance[
        "packages"
    ][
        "flash_attn"
    ]
    is None
):

    raise RuntimeError(
        "The pinned OpenVLA get_vla() loader "
        "uses attn_implementation='flash_attention_2', "
        "but flash-attn is not installed. "
        "Install a compatible FlashAttention build "
        "on the remote GPU environment before "
        "real model loading."
    )

if (
    precision in {
        "8bit",
        "4bit",
    }
    and
    provenance[
        "packages"
    ][
        "bitsandbytes"
    ]
    is None
):

    raise RuntimeError(
        "Quantized loading requested but "
        "bitsandbytes is not installed."
    )


# ==============================================================
# Reproducibility
# ==============================================================

set_reproducibility_seed(
    args.seed
)


# ==============================================================
# Heavy imports only after safety gate
# ==============================================================

from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
)

from experiments.robot.openvla_utils import (
    get_processor,
    get_vla,
)


# ==============================================================
# Official OpenVLA configuration
# ==============================================================

cfg = SimpleNamespace(
    model_family=
        "openvla",

    pretrained_checkpoint=
        args.checkpoint,

    load_in_8bit=
        args.load_in_8bit,

    load_in_4bit=
        args.load_in_4bit,

    center_crop=
        args.center_crop,

    unnorm_key=
        args.task_suite,
)


# ==============================================================
# Load real model
# ==============================================================

print("\n" + "=" * 80)
print("LOADING OPENVLA")
print("=" * 80)


vla = get_vla(
    cfg
)


processor = get_processor(
    cfg
)


provenance[
    "checkpoint_loaded"
] = True


# ==============================================================
# Validate normalization statistics
# ==============================================================

(
    resolved_unnorm_key,
    available_unnorm_keys,
) = resolve_unnorm_key(
    vla,
    args.task_suite,
)


cfg.unnorm_key = (
    resolved_unnorm_key
)


provenance[
    "resolved_unnorm_key"
] = resolved_unnorm_key


provenance[
    "available_unnorm_keys"
] = available_unnorm_keys


print("\nRequested unnorm key:")
print(
    args.task_suite
)


print("\nResolved unnorm key:")
print(
    resolved_unnorm_key
)


print("\nAvailable normalization keys:")
print(
    available_unnorm_keys
)


# ==============================================================
# Create thesis OpenVLA policy
# ==============================================================

policy_config = (
    OpenVLAPolicyConfig(
        base_vla_name=
            args.checkpoint,

        unnorm_key=
            resolved_unnorm_key,

        center_crop=
            args.center_crop,
    )
)


predictor = (
    OfficialOpenVLAPredictor(
        vla=vla,

        processor=processor,

        config=policy_config,
    )
)


policy = OpenVLAPolicy(
    predictor=predictor,

    config=policy_config,
)


# ==============================================================
# LIBERO benchmark
# ==============================================================

benchmark_dict = (
    benchmark.get_benchmark_dict()
)


if (
    args.task_suite
    not in benchmark_dict
):

    raise KeyError(
        f"Unknown LIBERO suite: "
        f"{args.task_suite}"
    )


task_suite = (
    benchmark_dict[
        args.task_suite
    ]()
)


task = task_suite.get_task(
    args.task_id
)


initial_states = (
    task_suite.get_task_init_states(
        args.task_id
    )
)


if (
    args.init_state_id
    >=
    len(initial_states)
):

    raise IndexError(
        "Initial-state ID exceeds "
        "available benchmark states."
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
        args.init_state_id
    ]
)


dummy_action = (
    get_libero_dummy_action(
        "openvla"
    )
)


for _ in range(
    args.wait_steps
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
# Official OpenVLA image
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
# Genuine OpenVLA prediction
# ==============================================================

print("\n" + "=" * 80)
print("RUNNING GENUINE OPENVLA INFERENCE")
print("=" * 80)


policy_input = PolicyInput(
    image=image,
    instruction=instruction,
)


with torch.inference_mode():

    policy_output = (
        policy.predict(
            policy_input
        )
    )


env_action = np.asarray(
    policy_output.action,
    dtype=np.float64,
)


raw_model_action = np.asarray(
    policy_output.metadata[
        "raw_model_action"
    ],
    dtype=np.float64,
)


# ==============================================================
# Execute predicted action
# ==============================================================

obs_after = obs


for _ in range(
    args.execute_steps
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


task_success = bool(
    env.check_success()
)


# ==============================================================
# Result
# ==============================================================

provenance[
    "inference_executed"
] = True


provenance[
    "result"
] = {
    "instruction":
        instruction,

    "model_image_shape":
        list(
            image.shape
        ),

    "model_image_sha256":
        image_sha256(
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

    "reward_after_last_step":
        float(
            reward
        ),

    "done_after_last_step":
        bool(
            done
        ),

    "task_success":
        task_success,
}


RESULT_PATH = (
    OUTPUT_DIR
    / "remote_openvla_smoke_result.json"
)


save_json(
    RESULT_PATH,
    provenance,
)


env.close()


# ==============================================================
# Display
# ==============================================================

print("\nInstruction:")
print(
    instruction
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


print("\nTask success:")
print(
    task_success
)


print("\nSaved:")
print(
    RESULT_PATH
)


print("\n" + "=" * 80)
print("GENUINE OPENVLA SMOKE TEST COMPLETE")
print("=" * 80)
