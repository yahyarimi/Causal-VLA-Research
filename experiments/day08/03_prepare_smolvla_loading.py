"""
Day 8: Prepare SmolVLA for controlled local loading.

1. Inspect the downloaded SmolVLA checkpoint.
2. Inspect its saved model configuration.
3. Identify the exact underlying SmolVLM revision.
4. Download only backbone configuration and processor assets.
5. Verify that the assets load locally.
6. Inspect checkpoint tensor metadata without loading weights.

No neural network is instantiated.
"""

import json
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open

from transformers import (
    AutoConfig,
    AutoProcessor,
)


HOME = Path.home()

PROJECT = HOME / "msc_thesis/project"

CHECKPOINT = (
    HOME
    / "msc_thesis/checkpoints/smolvla_libero"
)

BACKBONE_ROOT = (
    HOME
    / "msc_thesis/checkpoints"
)

BACKBONE_DIR = (
    BACKBONE_ROOT
    / "smolvlm_backbone_assets"
)

OUTPUT = PROJECT / "outputs/day08"

OUTPUT.mkdir(parents=True, exist_ok=True)

BACKBONE_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


print("=" * 72)
print("DAY 8: PREPARE SMOLVLA MODEL LOADING")
print("=" * 72)


# ---------------------------------------------------
# 1. Read existing checkpoint configuration
# ---------------------------------------------------

with open(
    CHECKPOINT / "config.json",
    encoding="utf-8",
) as f:

    checkpoint_config = json.load(f)


model_id = checkpoint_config["vlm_model_name"]


print("\nSmolVLA configuration")

print("Underlying VLM:", model_id)

print(
    "Saved load_vlm_weights value:",
    checkpoint_config.get(
        "load_vlm_weights",
        "Not explicitly specified",
    ),
)

print(
    "Saved device:",
    checkpoint_config.get("device"),
)


# ---------------------------------------------------
# 2. Inspect existing checkpoint without loading it
# ---------------------------------------------------

weights_path = CHECKPOINT / "model.safetensors"

dtype_counts = Counter()

dtype_bytes = Counter()

tensor_count = 0


bytes_per_element = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


with safe_open(
    str(weights_path),
    framework="pt",
    device="cpu",
) as f:

    for key in f.keys():

        tensor = f.get_slice(key)

        shape = tensor.get_shape()

        dtype = tensor.get_dtype()

        elements = 1

        for dimension in shape:
            elements *= dimension

        tensor_count += 1

        dtype_counts[dtype] += 1

        if dtype in bytes_per_element:

            dtype_bytes[dtype] += (
                elements * bytes_per_element[dtype]
            )


print("\nCheckpoint tensor metadata")

print("Tensor count:", tensor_count)

print("Tensor dtypes:", dict(dtype_counts))

print(
    "Estimated tensor storage bytes:",
    dict(dtype_bytes),
)


# ---------------------------------------------------
# 3. Identify exact backbone revision
# ---------------------------------------------------

api = HfApi()

info = api.model_info(
    repo_id=model_id,
    files_metadata=True,
)

revision = info.sha


print("\nBackbone revision:")

print(revision)


# ---------------------------------------------------
# 4. Select only lightweight assets
# ---------------------------------------------------

patterns = [
    "*.json",
    "*.txt",
    "*.model",
    "*.jinja",
    "*.tiktoken",
]


selected_files = []

estimated_bytes = 0


for item in info.siblings:

    name = item.rfilename

    if any(
        Path(name).match(pattern)
        for pattern in patterns
    ):

        if item.size is None:

            raise RuntimeError(
                f"Unknown file size: {name}"
            )

        selected_files.append(name)

        estimated_bytes += item.size


print("\nSelected backbone assets:")

for name in selected_files:
    print(name)


print(
    "\nEstimated download size:",
    round(estimated_bytes / 1024**2, 2),
    "MiB",
)


# Guard against accidentally downloading
# unexpectedly large files.

MAX_DOWNLOAD_BYTES = 300 * 1024**2


if estimated_bytes > MAX_DOWNLOAD_BYTES:

    raise RuntimeError(
        "Selected assets exceed 300 MiB. "
        "Download cancelled."
    )


# ---------------------------------------------------
# 5. Download configuration and processor assets
# ---------------------------------------------------

print("\nDownloading lightweight backbone assets...")


snapshot_download(
    repo_id=model_id,
    revision=revision,
    local_dir=str(BACKBONE_DIR),
    allow_patterns=patterns,
    max_workers=2,
)


# ---------------------------------------------------
# 6. Verify assets using local files only
# ---------------------------------------------------

print("\nTesting local configuration...")


backbone_config = AutoConfig.from_pretrained(
    str(BACKBONE_DIR),
    local_files_only=True,
)


print(
    "Backbone configuration:",
    type(backbone_config).__name__,
)


print("\nTesting local processor...")


backbone_processor = AutoProcessor.from_pretrained(
    str(BACKBONE_DIR),
    local_files_only=True,
)


print(
    "Backbone processor:",
    type(backbone_processor).__name__,
)


# ---------------------------------------------------
# 7. Save reproducibility record
# ---------------------------------------------------

report = {
    "smolvla_checkpoint":
        "HuggingFaceVLA/smolvla_libero",

    "smolvla_revision":
        "6721902bc4d61e50a3bfdb11dfb4cb626f05d102",

    "backbone_model":
        model_id,

    "backbone_revision":
        revision,

    "backbone_assets_directory":
        str(BACKBONE_DIR),

    "selected_backbone_files":
        selected_files,

    "tensor_count":
        tensor_count,

    "tensor_dtype_counts":
        dict(dtype_counts),

    "estimated_tensor_storage_bytes":
        dict(dtype_bytes),

    "backbone_configuration_loaded":
        True,

    "backbone_processor_loaded":
        True,

    "smolvla_model_loaded":
        False,

    "learned_inference_executed":
        False,
}


report_path = (
    OUTPUT
    / "smolvla_loading_preparation.json"
)


with open(
    report_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
    )


print("\nSaved:", report_path)

print("\n" + "=" * 72)

print("MODEL-LOADING PREPARATION COMPLETE")

print("No separate backbone weights downloaded.")

print("No neural network instantiated.")

print("=" * 72)
