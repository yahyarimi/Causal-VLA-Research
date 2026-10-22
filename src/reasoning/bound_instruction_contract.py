"""Day 29: local observation-instruction consistency contract.

Observation arrays and instruction metadata originate from one
descriptor-bound LIBERO HDF5 read.

A fresh descriptor-bound reread verifies local consistency.
Neither matching hashes nor metadata establish independent
dataset authenticity or runtime instruction authorization.

No expert actions, future observations, gold reasoning,
model loading, or training are included.
"""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from src.reasoning.libero_bound_source import (
    BoundObservations,
    BoundReadReceipt,
    BoundTaskMetadata,
    _observation_digest,
    read_bound_train_sample,
)


@dataclass(frozen=True)
class LocalObservationInstructionRecord:
    observations: BoundObservations
    metadata_audit: BoundTaskMetadata
    source_receipt: BoundReadReceipt
    local_binding_sha256: str
    contract_version: str = "day29_local_consistency_v1"


def _fingerprint_binding(receipt, metadata):
    payload = {
        "task_file": receipt.task_file,
        "episode_id": receipt.episode_id,
        "timestep": receipt.timestep,
        "split": receipt.split,
        "source_receipt_sha256": receipt.receipt_sha256,
        "observation_sha256": receipt.observation_sha256,
        "problem_info_sha256": metadata.problem_info_sha256,
        "language_instruction": metadata.language_instruction,
        "contract_version": "day29_local_consistency_v1",
    }

    return sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def _observation_arrays(obs):
    if not isinstance(obs, BoundObservations):
        raise TypeError("Invalid observation structure")

    arrays = (
        obs.agentview_rgb,
        obs.eye_in_hand_rgb,
        obs.ee_states,
        obs.gripper_states,
    )

    shapes = (
        (128, 128, 3),
        (128, 128, 3),
        (6,),
        (2,),
    )

    dtypes = (
        np.dtype("uint8"),
        np.dtype("uint8"),
        np.dtype("float64"),
        np.dtype("float64"),
    )

    for array, shape, dtype in zip(arrays, shapes, dtypes):
        if not isinstance(array, np.ndarray):
            raise TypeError("Observation field is not an array")

        if array.shape != shape:
            raise ValueError("Invalid observation field shape")

        if array.dtype != dtype:
            raise ValueError("Invalid observation field dtype")

        if not np.isfinite(array).all():
            raise ValueError("Nonfinite observation field")

    return arrays


def _require_local_metadata(metadata):
    if not isinstance(metadata, BoundTaskMetadata):
        raise TypeError("Invalid metadata structure")

    if metadata.metadata_source != "local_hdf5_problem_info":
        raise ValueError("Unexpected metadata source")

    if (
        not isinstance(metadata.language_instruction, str)
        or not metadata.language_instruction.strip()
        or len(metadata.language_instruction) > 1024
    ):
        raise ValueError("Invalid diagnostic instruction")

    if (
        not isinstance(metadata.problem_info_sha256, str)
        or len(metadata.problem_info_sha256) != 64
        or any(
            char not in "0123456789abcdef"
            for char in metadata.problem_info_sha256
        )
    ):
        raise ValueError("Invalid problem-info fingerprint")

    for flag in (
        metadata.original_metadata_authenticated,
        metadata.runtime_instruction_authenticated,
        metadata.policy_instruction_authorized,
    ):
        if flag is not False:
            raise PermissionError(
                "Unsupported metadata authorization flag"
            )


def _require_local_receipt(receipt):
    if not isinstance(receipt, BoundReadReceipt):
        raise TypeError("Invalid source receipt")

    if receipt.split != "train":
        raise PermissionError("Only TRAIN split is permitted")

    if type(receipt.timestep) is not int:
        raise ValueError("Invalid receipt timestep")

    for flag in (
        receipt.acquisition_authenticated,
        receipt.physical_capture_time_verified,
        receipt.reasoning_conditioning_authorized,
    ):
        if flag is not False:
            raise PermissionError(
                "Unsupported source authorization flag"
            )


def read_local_observation_instruction(
    task_file,
    episode_id,
    timestep,
):
    """Create an audit record from one opened LIBERO source."""

    sample = read_bound_train_sample(
        task_file,
        episode_id,
        timestep,
    )

    _observation_arrays(sample.observations)
    _require_local_metadata(sample.metadata_audit)
    _require_local_receipt(sample.receipt)

    return LocalObservationInstructionRecord(
        observations=sample.observations,
        metadata_audit=sample.metadata_audit,
        source_receipt=sample.receipt,
        local_binding_sha256=_fingerprint_binding(
            sample.receipt,
            sample.metadata_audit,
        ),
    )


def verify_local_observation_instruction(record):
    """Verify the record against a fresh local HDF5 read.

    A consistent replacement of the underlying dataset itself
    could still pass; this is not an authenticity verifier.
    """

    if not isinstance(
        record, LocalObservationInstructionRecord
    ):
        raise TypeError("Invalid local contract record")

    if record.contract_version != "day29_local_consistency_v1":
        raise ValueError("Unsupported contract version")

    arrays = _observation_arrays(record.observations)

    _require_local_metadata(record.metadata_audit)
    _require_local_receipt(record.source_receipt)

    observed_digest = _observation_digest(arrays)

    if observed_digest != record.source_receipt.observation_sha256:
        raise ValueError(
            "Observation does not match claimed source digest"
        )

    expected_binding = _fingerprint_binding(
        record.source_receipt,
        record.metadata_audit,
    )

    if record.local_binding_sha256 != expected_binding:
        raise ValueError("Local binding fingerprint mismatch")

    receipt = record.source_receipt

    reference = read_bound_train_sample(
        receipt.task_file,
        receipt.episode_id,
        receipt.timestep,
    )

    if reference.receipt != receipt:
        raise ValueError(
            "Receipt differs from current local source"
        )

    if reference.metadata_audit != record.metadata_audit:
        raise ValueError(
            "Instruction metadata differs from local source"
        )

    reference_arrays = _observation_arrays(
        reference.observations
    )

    if not all(
        np.array_equal(left, right)
        for left, right in zip(arrays, reference_arrays)
    ):
        raise ValueError(
            "Observations differ from current local source"
        )

    if (
        _fingerprint_binding(
            reference.receipt,
            reference.metadata_audit,
        ) != record.local_binding_sha256
    ):
        raise ValueError(
            "Source-to-instruction local binding mismatch"
        )

    return {
        "same_opened_source_at_record_creation": True,
        "local_observation_consistency": True,
        "local_instruction_consistency": True,
        "local_episode_and_timestep_consistency": True,
        "independent_dataset_authenticated": False,
        "physical_capture_time_verified": False,
        "runtime_instruction_authenticated": False,
        "non_oracle_reasoning_generator_verified": False,
        "adapter_conditioning_authorized": False,
    }


def require_authenticated_runtime_instruction(record):
    """Fail closed: local diagnostic metadata grants no authority."""

    if not isinstance(
        record, LocalObservationInstructionRecord
    ):
        raise TypeError("Invalid local contract record")

    raise PermissionError(
        "Local instruction consistency is not authenticated "
        "runtime instruction provenance"
    )
