"""Descriptor-bound local LIBERO source diagnostics.

Reads only current-timestep observations and separately inspects
task metadata from one opened HDF5 file object.

This does not authenticate dataset acquisition, physical capture
time, runtime task instructions, or downstream inference inputs.
No actions, rewards, future observations or gold labels are read.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import re
import stat

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    Path.home()
    / "msc_thesis/data/libero/datasets/libero_spatial"
)

MANIFEST = ROOT / (
    "outputs/day21/03_episode_level_split_manifest.json"
)

FIELDS = (
    "obs/agentview_rgb",
    "obs/eye_in_hand_rgb",
    "obs/ee_states",
    "obs/gripper_states",
)


@dataclass(frozen=True)
class BoundReadReceipt:
    task_file: str
    episode_id: str
    timestep: int
    split: str
    device_id: int
    inode: int
    file_size: int
    file_mtime_ns: int
    observation_sha256: str
    receipt_sha256: str
    acquisition_authenticated: bool = False
    physical_capture_time_verified: bool = False
    reasoning_conditioning_authorized: bool = False


@dataclass(frozen=True)
class BoundTaskMetadata:
    language_instruction: str
    problem_info_sha256: str
    metadata_source: str = "local_hdf5_problem_info"
    original_metadata_authenticated: bool = False
    runtime_instruction_authenticated: bool = False
    policy_instruction_authorized: bool = False


@dataclass(frozen=True)
class BoundObservations:
    agentview_rgb: np.ndarray
    eye_in_hand_rgb: np.ndarray
    ee_states: np.ndarray
    gripper_states: np.ndarray


@dataclass(frozen=True)
class BoundDatasetRead:
    observations: BoundObservations
    metadata_audit: BoundTaskMetadata
    receipt: BoundReadReceipt


def _validate_request(task_file, episode_id, timestep):
    if (
        not isinstance(task_file, str)
        or re.fullmatch(
            r"[A-Za-z0-9_]+\.hdf5", task_file
        ) is None
    ):
        raise ValueError("Invalid dataset filename")

    if (
        not isinstance(episode_id, str)
        or re.fullmatch(
            r"demo_[0-9]+", episode_id
        ) is None
    ):
        raise ValueError("Invalid episode ID")

    if type(timestep) is not int or timestep < 0:
        raise ValueError("Invalid timestep")


def _require_train_episode(task_file, episode_id):
    manifest = json.loads(
        MANIFEST.read_text(encoding="utf-8")
    )

    gid = f"{task_file}::{episode_id}"

    matches = [
        entry["split"]
        for entry in manifest["assignments"]
        if entry["global_episode_id"] == gid
    ]

    if len(matches) != 1:
        raise ValueError(
            "Episode not uniquely listed in split manifest"
        )

    if matches[0] != "train":
        raise PermissionError(
            "Only TRAIN episodes are permitted"
        )

    return "train"


def parse_problem_info(value):
    """Parse local metadata, without granting it authority."""

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="strict")

    if not isinstance(value, str):
        raise ValueError("Unsupported problem_info attribute")

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("Malformed problem_info JSON") from exc

    if not isinstance(parsed, dict):
        raise ValueError("problem_info must be a JSON object")

    instruction = parsed.get("language_instruction")

    if (
        not isinstance(instruction, str)
        or not instruction.strip()
        or len(instruction) > 1024
    ):
        raise ValueError("Invalid metadata instruction")

    return BoundTaskMetadata(
        language_instruction=instruction,
        problem_info_sha256=hashlib.sha256(
            value.encode("utf-8")
        ).hexdigest(),
    )


@contextmanager
def _open_bound_hdf5(task_file):
    """Keep directory and file descriptors open during the read."""

    for name in ("O_NOFOLLOW", "O_DIRECTORY", "O_CLOEXEC"):
        if not hasattr(os, name):
            raise RuntimeError(
                "Required Linux file protection missing: " + name
            )

    if DATA_ROOT.is_symlink():
        raise PermissionError("Dataset root is a symlink")

    root_fd = None
    file_fd = None

    try:
        root_fd = os.open(
            DATA_ROOT,
            os.O_RDONLY
            | os.O_DIRECTORY
            | os.O_NOFOLLOW
            | os.O_CLOEXEC,
        )

        if not stat.S_ISDIR(os.fstat(root_fd).st_mode):
            raise ValueError("Invalid dataset root")

        file_fd = os.open(
            task_file,
            os.O_RDONLY
            | os.O_NOFOLLOW
            | os.O_CLOEXEC,
            dir_fd=root_fd,
        )

        opened = os.fstat(file_fd)

        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_size <= 0
        ):
            raise ValueError("Invalid opened dataset file")

        with os.fdopen(file_fd, "rb", closefd=True) as source:
            file_fd = None

            with h5py.File(
                source,
                mode="r",
                driver="fileobj",
            ) as handle:
                yield handle, source, opened

    finally:
        if file_fd is not None:
            os.close(file_fd)

        if root_fd is not None:
            os.close(root_fd)


def _observation_digest(arrays):
    digest = hashlib.sha256()

    for name, value in zip(FIELDS, arrays):
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(
            json.dumps(list(value.shape)).encode("utf-8")
        )
        digest.update(
            np.ascontiguousarray(value).tobytes()
        )

    return digest.hexdigest()


def read_bound_train_sample(
    task_file,
    episode_id,
    timestep,
):
    """Read one TRAIN transition from an already-opened file object.

    Metadata is returned separately for diagnostic inspection.
    No model-ready policy dictionary or authorization is created.
    """

    _validate_request(task_file, episode_id, timestep)

    split = _require_train_episode(
        task_file, episode_id
    )

    with _open_bound_hdf5(task_file) as (
        handle, source, opened
    ):
        if "data" not in handle:
            raise ValueError("Missing HDF5 data group")

        data = handle["data"]

        if episode_id not in data:
            raise ValueError("Episode not found")

        episode = data[episode_id]

        if "problem_info" not in data.attrs:
            raise ValueError("Missing problem_info metadata")

        metadata = parse_problem_info(
            data.attrs["problem_info"]
        )

        expected_shapes = (
            (128, 128, 3),
            (128, 128, 3),
            (6,),
            (2,),
        )

        expected_dtypes = (
            np.dtype("uint8"),
            np.dtype("uint8"),
            np.dtype("float64"),
            np.dtype("float64"),
        )

        lengths = []
        for field in FIELDS:
            if field not in episode:
                raise ValueError(
                    "Missing observation: " + field
                )

            lengths.append(
                int(episode[field].shape[0])
            )

        if len(set(lengths)) != 1:
            raise ValueError(
                "Observation stream length mismatch"
            )

        if timestep >= lengths[0]:
            raise IndexError("Timestep outside observation stream")

        arrays = []

        for field, shape, dtype in zip(
            FIELDS, expected_shapes, expected_dtypes
        ):
            value = np.array(
                episode[field][timestep],
                copy=True,
            )

            if value.shape != shape:
                raise ValueError(
                    "Unexpected shape: " + field
                )

            if value.dtype != dtype:
                raise ValueError(
                    "Unexpected dtype: " + field
                )

            if not np.isfinite(value).all():
                raise ValueError(
                    "Nonfinite observation: " + field
                )

            value.setflags(write=False)
            arrays.append(value)

        finished = os.fstat(source.fileno())

        if (
            (opened.st_dev, opened.st_ino)
            != (finished.st_dev, finished.st_ino)
        ):
            raise RuntimeError(
                "Opened file identity changed"
            )

        if (
            opened.st_size != finished.st_size
            or opened.st_mtime_ns != finished.st_mtime_ns
        ):
            raise RuntimeError(
                "Opened file metadata changed"
            )

    payload_sha = _observation_digest(arrays)

    receipt_fields = {
        "task_file": task_file,
        "episode_id": episode_id,
        "timestep": timestep,
        "split": split,
        "device_id": opened.st_dev,
        "inode": opened.st_ino,
        "file_size": opened.st_size,
        "file_mtime_ns": opened.st_mtime_ns,
        "observation_sha256": payload_sha,
    }

    receipt_sha = hashlib.sha256(
        json.dumps(
            receipt_fields,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    return BoundDatasetRead(
        observations=BoundObservations(*arrays),
        metadata_audit=metadata,
        receipt=BoundReadReceipt(
            **receipt_fields,
            receipt_sha256=receipt_sha,
        ),
    )
