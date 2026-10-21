"""Controlled, read-only LIBERO observation access.

Uses the fixed local LIBERO-Spatial root and Day 21 split manifest.
Reads only current-timestep camera and robot-state observations.

Receipts document a local HDF5 read; they do not authenticate
dataset acquisition, original capture time, or downstream tensors.
No expert actions, gold labels, or task annotations are loaded.
"""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re
import stat

import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    Path.home()
    / "msc_thesis/data/libero/datasets/libero_spatial"
)

SPLIT_MANIFEST = (
    PROJECT_ROOT
    / "outputs/day21/03_episode_level_split_manifest.json"
)

FILE_PATTERN = re.compile(r"[A-Za-z0-9_]+\.hdf5")
EPISODE_PATTERN = re.compile(r"demo_[0-9]+")

OBSERVATION_FIELDS = (
    "obs/agentview_rgb",
    "obs/eye_in_hand_rgb",
    "obs/ee_states",
    "obs/gripper_states",
)


@dataclass(frozen=True)
class LocalReadReceipt:
    source_kind: str
    task_file: str
    episode_id: str
    timestep: int
    manifest_split: str
    observation_sha256: str
    read_operation_sha256: str
    dataset_file_size: int
    dataset_file_mtime_ns: int
    actual_dataset_origin_authenticated: bool = False
    original_capture_time_verified: bool = False
    reasoning_conditioning_authorized: bool = False


@dataclass(frozen=True)
class CurrentObservation:
    agentview_rgb: np.ndarray
    eye_in_hand_rgb: np.ndarray
    ee_states: np.ndarray
    gripper_states: np.ndarray
    receipt: LocalReadReceipt


def _validate_request(task_file, episode_id, timestep):
    if (
        not isinstance(task_file, str)
        or FILE_PATTERN.fullmatch(task_file) is None
    ):
        raise ValueError("Invalid task filename")

    if (
        not isinstance(episode_id, str)
        or EPISODE_PATTERN.fullmatch(episode_id) is None
    ):
        raise ValueError("Invalid episode identifier")

    if type(timestep) is not int or timestep < 0:
        raise ValueError("Invalid timestep")


def _validate_manifest_membership(task_file, episode_id):
    manifest = json.loads(
        SPLIT_MANIFEST.read_text(encoding="utf-8")
    )

    assignments = manifest["assignments"]
    gid = f"{task_file}::{episode_id}"

    matches = [
        entry["split"]
        for entry in assignments
        if entry["global_episode_id"] == gid
    ]

    if len(matches) != 1:
        raise ValueError(
            "Episode not uniquely listed in local split manifest"
        )

    if matches[0] != "train":
        raise PermissionError(
            "Reader restricted to TRAIN episodes"
        )

    return matches[0]


def _validate_dataset_path(task_file):
    if DATA_ROOT.is_symlink():
        raise PermissionError("Dataset root must not be a symlink")

    root = DATA_ROOT.resolve(strict=True)

    if not root.is_dir():
        raise ValueError("Dataset root is not a directory")

    candidate = DATA_ROOT / task_file

    if candidate.is_symlink():
        raise PermissionError("Dataset file symlinks are not accepted")

    path = candidate.resolve(strict=True)

    if path.parent != root:
        raise PermissionError("Dataset path escapes fixed root")

    info = path.stat(follow_symlinks=False)

    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Dataset path is not a regular file")

    return path


def _validate_array(name, value, shape, dtype):
    if value.shape != shape:
        raise ValueError(f"{name}: unexpected shape")

    if value.dtype != dtype:
        raise ValueError(f"{name}: unexpected dtype")

    if not np.isfinite(value).all():
        raise ValueError(f"{name}: nonfinite values")


def _digest_observations(arrays):
    digest = hashlib.sha256()

    for name, array in arrays:
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(
            json.dumps(list(array.shape)).encode("utf-8")
        )
        digest.update(
            np.ascontiguousarray(array).tobytes()
        )

    return digest.hexdigest()


def read_train_observation(
    task_file: str,
    episode_id: str,
    timestep: int,
) -> CurrentObservation:
    """Read current observations directly from a local TRAIN episode.

    This is a source-bound offline dataset reader, not a trusted
    runtime robot capture interface. No action or reasoning inputs
    are returned, and downstream conditioning remains unauthorized.
    """

    _validate_request(task_file, episode_id, timestep)

    split = _validate_manifest_membership(
        task_file, episode_id
    )

    path = _validate_dataset_path(task_file)

    before = path.stat(follow_symlinks=False)

    with h5py.File(path, "r") as handle:
        if "data" not in handle:
            raise ValueError("Missing HDF5 data group")

        data = handle["data"]

        if episode_id not in data:
            raise ValueError("Episode missing from HDF5 file")

        episode = data[episode_id]

        for field in OBSERVATION_FIELDS:
            if field not in episode:
                raise ValueError(
                    "Required observation missing: " + field
                )

        lengths = [
            int(episode[field].shape[0])
            for field in OBSERVATION_FIELDS
        ]

        if len(set(lengths)) != 1:
            raise ValueError("Observation stream length mismatch")

        if timestep >= lengths[0]:
            raise IndexError("Timestep outside observation stream")

        agentview = np.array(
            episode["obs/agentview_rgb"][timestep],
            copy=True,
        )

        wrist = np.array(
            episode["obs/eye_in_hand_rgb"][timestep],
            copy=True,
        )

        ee_states = np.array(
            episode["obs/ee_states"][timestep],
            copy=True,
        )

        gripper = np.array(
            episode["obs/gripper_states"][timestep],
            copy=True,
        )

    after = path.stat(follow_symlinks=False)

    if (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_ino != after.st_ino
        or before.st_dev != after.st_dev
    ):
        raise RuntimeError(
            "Dataset file metadata changed during read"
        )

    _validate_array(
        "agentview", agentview,
        (128, 128, 3), np.dtype("uint8")
    )
    _validate_array(
        "wrist", wrist,
        (128, 128, 3), np.dtype("uint8")
    )
    _validate_array(
        "ee_states", ee_states,
        (6,), np.dtype("float64")
    )
    _validate_array(
        "gripper", gripper,
        (2,), np.dtype("float64")
    )

    observations = (
        ("obs/agentview_rgb", agentview),
        ("obs/eye_in_hand_rgb", wrist),
        ("obs/ee_states", ee_states),
        ("obs/gripper_states", gripper),
    )

    payload_digest = _digest_observations(observations)

    receipt_data = {
        "source_kind": "local_libero_hdf5_read",
        "task_file": task_file,
        "episode_id": episode_id,
        "timestep": timestep,
        "manifest_split": split,
        "observation_sha256": payload_digest,
        "dataset_file_size": before.st_size,
        "dataset_file_mtime_ns": before.st_mtime_ns,
    }

    read_digest = hashlib.sha256(
        json.dumps(
            receipt_data,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    receipt = LocalReadReceipt(
        **receipt_data,
        read_operation_sha256=read_digest,
    )

    # Avoid accidental in-place changes to diagnostic arrays.
    # This is not a security boundary against malicious callers.
    for _, array in observations:
        array.setflags(write=False)

    return CurrentObservation(
        agentview_rgb=agentview,
        eye_in_hand_rgb=wrist,
        ee_states=ee_states,
        gripper_states=gripper,
        receipt=receipt,
    )
