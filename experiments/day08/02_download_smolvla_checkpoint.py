"""
Day 8: Download the complete pinned SmolVLA checkpoint.

Downloads:
- Model configuration
- Model weights
- Preprocessor configuration
- Preprocessor normalization statistics
- Postprocessor configuration
- Postprocessor normalization statistics

The checkpoint is stored outside the thesis Git repository.

This script does not load the model.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import snapshot_download


# ============================================================
# Configuration
# ============================================================

MODEL_ID = "HuggingFaceVLA/smolvla_libero"

REVISION = (
    "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
)

HOME = Path.home()

PROJECT_ROOT = (
    HOME / "msc_thesis" / "project"
)

CHECKPOINT_ROOT = (
    HOME / "msc_thesis" / "checkpoints"
)

CHECKPOINT_DIR = (
    CHECKPOINT_ROOT / "smolvla_libero"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "day08"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Required checkpoint files
# ============================================================

REQUIRED_FILES = [
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
]


EXPECTED_MODEL_BYTES = 1218047032


# ============================================================
# Storage check
# ============================================================

print("=" * 75)
print("DAY 8: PINNED SMOLVLA CHECKPOINT DOWNLOAD")
print("=" * 75)

disk = shutil.disk_usage(
    CHECKPOINT_ROOT
)

free_gib = (
    disk.free / 1024**3
)

print("\nModel:", MODEL_ID)
print("Revision:", REVISION)

print(
    "\nAvailable storage:",
    round(free_gib, 2),
    "GiB"
)


if free_gib < 5:

    raise RuntimeError(
        "Less than 5 GiB of storage available. "
        "Download cancelled."
    )


# ============================================================
# Download
# ============================================================

print("\nDownloading complete inference checkpoint...")

print(
    "Model weights will be stored outside "
    "the thesis Git repository."
)


downloaded_path = snapshot_download(
    repo_id=MODEL_ID,

    revision=REVISION,

    local_dir=str(
        CHECKPOINT_DIR
    ),

    allow_patterns=REQUIRED_FILES,

    max_workers=2,
)


downloaded_path = Path(
    downloaded_path
)


# ============================================================
# Verify required files
# ============================================================

print("\nVerifying checkpoint files...")

file_manifest = []


for filename in REQUIRED_FILES:

    path = (
        downloaded_path / filename
    )

    if not path.is_file():

        raise FileNotFoundError(
            f"Missing checkpoint file: {filename}"
        )


    size = path.stat().st_size


    file_manifest.append(
        {
            "filename": filename,

            "size_bytes": size,

            "exists": True,
        }
    )


    print(
        f"{filename}: {size:,} bytes"
    )


# ============================================================
# Verify model size
# ============================================================

model_path = (
    downloaded_path / "model.safetensors"
)


actual_model_bytes = (
    model_path.stat().st_size
)


if actual_model_bytes != EXPECTED_MODEL_BYTES:

    raise RuntimeError(
        "Unexpected model weight size.\n"
        f"Expected: {EXPECTED_MODEL_BYTES}\n"
        f"Actual: {actual_model_bytes}"
    )


print("\nModel weight size verified.")


# ============================================================
# Validate JSON files
# ============================================================

for filename in [
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
]:

    with open(
        downloaded_path / filename,
        "r",
        encoding="utf-8",
    ) as f:

        json.load(f)


print("Configuration JSON files validated.")


# ============================================================
# Save manifest
# ============================================================

manifest = {
    "timestamp_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "model_id":
        MODEL_ID,

    "revision":
        REVISION,

    "checkpoint_directory":
        str(downloaded_path),

    "files":
        file_manifest,

    "all_required_files_present":
        True,

    "model_weights_downloaded":
        True,

    "model_loaded":
        False,

    "inference_performed":
        False,
}


manifest_path = (
    OUTPUT_DIR
    / "smolvla_checkpoint_manifest.json"
)


with open(
    manifest_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        manifest,
        f,
        indent=2,
    )


print("\nSaved manifest:")
print(manifest_path)


print("\n" + "=" * 75)
print("CHECKPOINT DOWNLOAD AND VALIDATION COMPLETE")
print("=" * 75)
