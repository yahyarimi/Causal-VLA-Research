"""Descriptor-bound LIBERO source-to-tensor continuity.

Reads observations through the Day 28 opened-file reader,
then applies the established Day 23 camera/state transforms.

No task instructions, gold reasoning, actions, or future
observations enter the returned policy-observation dictionary.

Local re-reading is not independent dataset authentication.
"""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import torch

from src.reasoning.libero_bound_source import (
    BoundReadReceipt,
    read_bound_train_sample,
)
from src.reasoning.libero_tensor_bridge import (
    _prepare_camera,
    tensor_fingerprint,
)


PREPROCESSING = "day23_resize256_flip_hw_float32"

OBSERVATION_KEYS = frozenset({
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
})


@dataclass(frozen=True)
class BoundTensorBundle:
    observations: dict[str, torch.Tensor]
    source_receipt: BoundReadReceipt
    metadata_sha256: str
    tensor_sha256: str
    preprocessing: str = PREPROCESSING


def _build_observation_tensors(source):
    obs = source.observations

    state_np = np.concatenate([
        np.array(obs.ee_states, copy=True),
        np.array(obs.gripper_states, copy=True),
    ]).astype(np.float32)

    if state_np.shape != (8,):
        raise ValueError("Invalid robot state")

    if not np.isfinite(state_np).all():
        raise ValueError("Nonfinite robot state")

    with torch.no_grad():
        tensors = {
            "observation.images.image":
                _prepare_camera(obs.agentview_rgb),

            "observation.images.image2":
                _prepare_camera(obs.eye_in_hand_rgb),

            "observation.state":
                torch.from_numpy(state_np)
                .unsqueeze(0)
                .contiguous(),
        }

    if set(tensors) != OBSERVATION_KEYS:
        raise ValueError("Unexpected observation fields")

    return tensors


def read_bound_policy_observations(
    task_file,
    episode_id,
    timestep,
):
    """Return only current observations and diagnostic receipts."""

    source = read_bound_train_sample(
        task_file,
        episode_id,
        timestep,
    )

    tensors = _build_observation_tensors(source)

    return BoundTensorBundle(
        observations=tensors,
        source_receipt=source.receipt,
        metadata_sha256=(
            source.metadata_audit.problem_info_sha256
        ),
        tensor_sha256=tensor_fingerprint(tensors),
    )


def verify_bound_tensor_continuity(bundle):
    """Compare supplied tensors against a fresh descriptor-bound read.

    The comparison establishes consistency with the currently
    accessible local dataset. It does not prove acquisition origin
    or prevent a malicious actor from replacing that dataset.
    """

    if not isinstance(bundle, BoundTensorBundle):
        raise TypeError("Expected BoundTensorBundle")

    if not isinstance(bundle.source_receipt, BoundReadReceipt):
        raise TypeError("Expected BoundReadReceipt")

    if bundle.preprocessing != PREPROCESSING:
        raise ValueError("Unexpected preprocessing contract")

    if (
        not isinstance(bundle.metadata_sha256, str)
        or len(bundle.metadata_sha256) != 64
    ):
        raise ValueError("Invalid metadata fingerprint")

    observed_hash = tensor_fingerprint(
        bundle.observations
    )

    if observed_hash != bundle.tensor_sha256:
        raise ValueError("Tensor fingerprint mismatch")

    receipt = bundle.source_receipt

    reference = read_bound_policy_observations(
        receipt.task_file,
        receipt.episode_id,
        receipt.timestep,
    )

    if reference.source_receipt != receipt:
        raise ValueError("Opened-source receipt mismatch")

    if reference.metadata_sha256 != bundle.metadata_sha256:
        raise ValueError("Local metadata fingerprint mismatch")

    if reference.tensor_sha256 != bundle.tensor_sha256:
        raise ValueError("Source-to-tensor fingerprint mismatch")

    for key in OBSERVATION_KEYS:
        if not torch.equal(
            reference.observations[key],
            bundle.observations[key],
        ):
            raise ValueError(
                "Observation differs from local source: " + key
            )

    return {
        "descriptor_bound_reread_consistent": True,
        "tensor_preprocessing_consistent": True,
        "metadata_fingerprint_consistent": True,
        "original_dataset_authenticated": False,
        "physical_capture_time_verified": False,
        "runtime_instruction_authenticated": False,
        "non_oracle_generator_verified": False,
        "adapter_conditioning_authorized": False,
    }
