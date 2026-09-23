"""
Day 8: Controlled CPU loading of pretrained SmolVLA.

Objectives:
1. Load the pinned checkpoint entirely from local files.
2. Prevent additional backbone-weight downloads.
3. Restore checkpoint parameters with strict validation.
4. Measure loading time and system-memory consumption.
5. Confirm that model parameters remain on CPU.

No inference or LIBERO rollout is performed.
"""

import json
import os
import resource
import time
import traceback

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch

from lerobot.configs.policies import PreTrainedConfig

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)


# ============================================================
# Configuration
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

OUTPUT = PROJECT / "outputs/day08"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_PATH = (
    OUTPUT / "smolvla_cpu_loading_report.json"
)


# ============================================================
# Memory utilities
# ============================================================

PROCESS = psutil.Process(os.getpid())


def rss_gib():

    return (
        PROCESS.memory_info().rss
        / 1024**3
    )


def peak_rss_gib():

    # Linux ru_maxrss is reported in KiB.

    return (
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        / 1024**2
    )


def available_ram_gib():

    return (
        psutil.virtual_memory().available
        / 1024**3
    )


def log(message):

    print(
        message,
        flush=True,
    )


# ============================================================
# Preliminary checks
# ============================================================

log("=" * 75)

log(
    "DAY 8: CONTROLLED SMOLVLA CPU LOADING"
)

log("=" * 75)


required_files = [
    CHECKPOINT / "config.json",
    CHECKPOINT / "model.safetensors",
    BACKBONE / "config.json",
    BACKBONE / "processor_config.json",
]


for path in required_files:

    if not path.is_file():

        raise FileNotFoundError(
            f"Missing required file: {path}"
        )


initial_available = available_ram_gib()


log(
    f"\nAvailable system RAM: "
    f"{initial_available:.3f} GiB"
)


if initial_available < 8:

    raise RuntimeError(
        "Less than 8 GiB of system RAM available. "
        "Close unnecessary applications before loading."
    )


# ============================================================
# Reproducibility report
# ============================================================

report = {
    "timestamp_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "checkpoint":
        str(CHECKPOINT),

    "checkpoint_revision":
        "6721902bc4d61e50a3bfdb11dfb4cb626f05d102",

    "backbone_assets":
        str(BACKBONE),

    "backbone_revision":
        "7b375e1b73b11138ff12fe22c8f2822d8fe03467",

    "torch_version":
        torch.__version__,

    "initial_available_ram_gib":
        round(initial_available, 4),

    "initial_process_rss_gib":
        round(rss_gib(), 4),

    "device":
        "cpu",

    "separate_backbone_weights_loaded":
        False,

    "strict_checkpoint_loading":
        True,

    "model_loaded":
        False,

    "inference_executed":
        False,
}


start_time = time.perf_counter()


# ============================================================
# Configure model
# ============================================================

try:

    log(
        "\nLoading local SmolVLA configuration..."
    )


    config = PreTrainedConfig.from_pretrained(
        str(CHECKPOINT),
        local_files_only=True,
    )


    log(
        "Saved device: "
        f"{config.device}"
    )


    log(
        "Saved load_vlm_weights: "
        f"{config.load_vlm_weights}"
    )


    # Override the saved configuration for our
    # local CPU experiment.

    config.device = "cpu"

    config.load_vlm_weights = False

    config.vlm_model_name = str(
        BACKBONE
    )


    log(
        "\nExperimental configuration:"
    )

    log(
        f"Device: {config.device}"
    )

    log(
        "Load separate backbone weights: "
        f"{config.load_vlm_weights}"
    )

    log(
        "Local backbone assets: "
        f"{config.vlm_model_name}"
    )


    report[
        "configuration_overrides"
    ] = {
        "device":
            config.device,

        "load_vlm_weights":
            config.load_vlm_weights,

        "vlm_model_name":
            config.vlm_model_name,
    }


    log(
        "\nProcess RSS before loading: "
        f"{rss_gib():.3f} GiB"
    )


    # ========================================================
    # Construct and restore the complete checkpoint
    # ========================================================

    log(
        "\nConstructing SmolVLA and loading "
        "pretrained parameters..."
    )


    model = SmolVLAPolicy.from_pretrained(
        str(CHECKPOINT),

        config=config,

        local_files_only=True,

        strict=True,
    )


    model.eval()


    load_duration = (
        time.perf_counter() - start_time
    )


    log(
        "\nCheckpoint loading completed."
    )


    # ========================================================
    # Verify parameters
    # ========================================================

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )


    device_counts = Counter()

    dtype_counts = Counter()


    for parameter in model.parameters():

        device_counts[
            str(parameter.device)
        ] += parameter.numel()

        dtype_counts[
            str(parameter.dtype)
        ] += parameter.numel()


    log(
        "\nTotal model parameters: "
        f"{parameter_count:,}"
    )


    log(
        "\nParameter devices:"
    )

    log(
        str(
            dict(device_counts)
        )
    )


    log(
        "\nParameter dtypes:"
    )

    log(
        str(
            dict(dtype_counts)
        )
    )


    if not device_counts:

        raise RuntimeError(
            "No model parameters found."
        )


    if set(device_counts) != {"cpu"}:

        raise RuntimeError(
            "Model contains non-CPU parameters."
        )


    # ========================================================
    # Record measurements
    # ========================================================

    report.update(
        {
            "model_loaded":
                True,

            "model_parameter_count":
                parameter_count,

            "parameter_devices":
                dict(device_counts),

            "parameter_dtypes":
                dict(dtype_counts),

            "loading_duration_seconds":
                round(load_duration, 3),

            "final_process_rss_gib":
                round(rss_gib(), 4),

            "peak_process_rss_gib":
                round(peak_rss_gib(), 4),

            "final_available_ram_gib":
                round(
                    available_ram_gib(),
                    4,
                ),
        }
    )


    log(
        "\nLoading duration: "
        f"{load_duration:.2f} seconds"
    )


    log(
        "Current process RAM: "
        f"{rss_gib():.3f} GiB"
    )


    log(
        "Peak process RAM: "
        f"{peak_rss_gib():.3f} GiB"
    )


    log(
        "Remaining available RAM: "
        f"{available_ram_gib():.3f} GiB"
    )


    log(
        "\nStrict checkpoint restoration: PASS"
    )


except Exception as exc:

    report["error"] = {
        "type":
            type(exc).__name__,

        "message":
            str(exc),
    }


    report[
        "peak_process_rss_gib"
    ] = round(
        peak_rss_gib(),
        4,
    )


    log(
        "\nCPU loading failed:"
    )

    traceback.print_exc()


    raise


finally:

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


    log(
        "\nReport saved:"
    )

    log(
        str(REPORT_PATH)
    )


log("\n" + "=" * 75)

log("CPU LOADING EXPERIMENT COMPLETE")

log("No inference executed.")

log("=" * 75)
