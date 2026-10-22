"""Local LIBERO observation-to-tensor continuity diagnostics.

Reads current observations through the controlled HDF5 reader.
Applies the documented Day 23 image and robot-state transforms.
Re-reading checks local source continuity at audit time.

No task instruction, expert action, reward, future observation,
or gold reasoning annotation enters this bridge.

This does not authenticate original dataset acquisition,
physical capture time, or future downstream tensor usage.
"""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import torch
import torch.nn.functional as F

from src.reasoning.libero_observation_reader import (
    CurrentObservation,
    LocalReadReceipt,
    read_train_observation,
)


OBSERVATION_KEYS = frozenset({
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
})


@dataclass(frozen=True)
class LocalPolicyTensorBundle:
    policy_observations: dict[str, torch.Tensor]
    source_receipt: LocalReadReceipt
    tensor_sha256: str
    preprocessing: str = "day23_resize256_flip_hw_float32"


def _prepare_camera(image):
    if (
        not isinstance(image, np.ndarray)
        or image.shape != (128, 128, 3)
        or image.dtype != np.uint8
    ):
        raise ValueError("Invalid source camera array")

    # Copy before constructing tensors: the source reader returns
    # read-only diagnostic arrays.
    copied = np.array(image, copy=True)

    x = (
        torch.from_numpy(copied)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        / 255.0
    )

    x = F.interpolate(
        x,
        size=(256, 256),
        mode="bilinear",
        align_corners=False,
    )

    return torch.flip(x, dims=[2, 3]).contiguous()


def _prepare_observations(source):
    if not isinstance(source, CurrentObservation):
        raise TypeError("Expected controlled-reader observation")

    if (
        source.ee_states.shape != (6,)
        or source.gripper_states.shape != (2,)
    ):
        raise ValueError("Invalid robot-state arrays")

    state_np = np.concatenate([
        np.array(source.ee_states, copy=True),
        np.array(source.gripper_states, copy=True),
    ]).astype(np.float32)

    if not np.isfinite(state_np).all():
        raise ValueError("Nonfinite robot state")

    with torch.no_grad():
        return {
            "observation.images.image":
                _prepare_camera(source.agentview_rgb),
            "observation.images.image2":
                _prepare_camera(source.eye_in_hand_rgb),
            "observation.state":
                torch.from_numpy(state_np)
                .unsqueeze(0)
                .contiguous(),
        }


def tensor_fingerprint(observations):
    if not isinstance(observations, dict):
        raise TypeError("Observations must be a dictionary")

    if set(observations) != OBSERVATION_KEYS:
        raise ValueError("Unexpected observation keys")

    expected_shapes = {
        "observation.images.image": (1, 3, 256, 256),
        "observation.images.image2": (1, 3, 256, 256),
        "observation.state": (1, 8),
    }

    digest = sha256()

    for key in sorted(OBSERVATION_KEYS):
        tensor = observations[key]

        if not isinstance(tensor, torch.Tensor):
            raise TypeError("Observation must be a tensor")

        if tuple(tensor.shape) != expected_shapes[key]:
            raise ValueError("Unexpected observation tensor shape")

        if tensor.dtype != torch.float32:
            raise ValueError("Unexpected observation tensor dtype")

        if not torch.isfinite(tensor).all().item():
            raise ValueError("Nonfinite observation tensor")

        if tensor.device.type != "cpu":
            raise ValueError("Continuity audit requires CPU tensors")

        value = tensor.detach().contiguous()

        digest.update(key.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(
            json.dumps(list(value.shape)).encode("utf-8")
        )
        digest.update(value.numpy().tobytes())

    return digest.hexdigest()


def read_local_policy_tensors(
    task_file,
    episode_id,
    timestep,
):
    """Construct a fresh diagnostic bundle directly from the reader."""

    source = read_train_observation(
        task_file,
        episode_id,
        timestep,
    )

    tensors = _prepare_observations(source)

    return LocalPolicyTensorBundle(
        policy_observations=tensors,
        source_receipt=source.receipt,
        tensor_sha256=tensor_fingerprint(tensors),
    )


def verify_local_tensor_continuity(bundle):
    """Re-read the local dataset and compare the actual tensors.

    This detects substitution relative to the currently available
    local HDF5 source. It does not authenticate that source itself.
    """

    if not isinstance(bundle, LocalPolicyTensorBundle):
        raise TypeError("Invalid bundle type")

    if not isinstance(bundle.source_receipt, LocalReadReceipt):
        raise TypeError("Invalid source receipt")

    if bundle.preprocessing != "day23_resize256_flip_hw_float32":
        raise ValueError("Unexpected preprocessing contract")

    if tensor_fingerprint(
        bundle.policy_observations
    ) != bundle.tensor_sha256:
        raise ValueError("Tensor fingerprint mismatch")

    receipt = bundle.source_receipt

    reference = read_local_policy_tensors(
        receipt.task_file,
        receipt.episode_id,
        receipt.timestep,
    )

    if reference.source_receipt != receipt:
        raise ValueError("Local source receipt mismatch")

    if reference.tensor_sha256 != bundle.tensor_sha256:
        raise ValueError("Local source-to-tensor mismatch")

    for key in OBSERVATION_KEYS:
        if not torch.equal(
            reference.policy_observations[key],
            bundle.policy_observations[key],
        ):
            raise ValueError("Tensor differs from current local source")

    return {
        "local_read_continuity_verified": True,
        "tensor_transform_consistency_verified": True,
        "original_dataset_authenticated": False,
        "physical_capture_time_verified": False,
        "task_instruction_provenance_verified": False,
        "reasoning_conditioning_authorized": False,
    }
