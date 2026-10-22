"""Day 29 observation-instruction-to-tensor audit boundary.

Builds model-shaped observation tensors from a verified local
observation-instruction record.

Instruction metadata remains separate from policy observations.
Local consistency is NOT independent origin authentication.
This module does not authorize reasoning-conditioned inference.
"""

from dataclasses import dataclass

import torch

from src.reasoning.bound_instruction_contract import (
    LocalObservationInstructionRecord,
    verify_local_observation_instruction,
)
from src.reasoning.bound_tensor_continuity import (
    _build_observation_tensors,
    read_bound_policy_observations,
)
from src.reasoning.libero_tensor_bridge import (
    tensor_fingerprint,
)


PREPROCESSING = "day23_resize256_flip_hw_float32"

ALLOWED_KEYS = frozenset({
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
})


@dataclass(frozen=True)
class InstructionTensorAudit:
    observations: dict[str, torch.Tensor]
    local_record: LocalObservationInstructionRecord
    tensor_sha256: str
    metadata_sha256: str
    preprocessing: str = PREPROCESSING


def build_instruction_tensor_audit(record):
    """Build observation tensors without importing instruction text."""

    if not isinstance(
        record, LocalObservationInstructionRecord
    ):
        raise TypeError("Invalid local instruction record")

    verify_local_observation_instruction(record)

    tensors = _build_observation_tensors(record)

    if set(tensors) != ALLOWED_KEYS:
        raise ValueError("Unexpected policy observation keys")

    return InstructionTensorAudit(
        observations=tensors,
        local_record=record,
        tensor_sha256=tensor_fingerprint(tensors),
        metadata_sha256=(
            record.metadata_audit.problem_info_sha256
        ),
    )


def verify_instruction_tensor_audit(bundle):
    """Check against both the local instruction contract and HDF5.

    Self-computed receipts and hashes are consistency evidence,
    not independently trusted signatures.
    """

    if not isinstance(bundle, InstructionTensorAudit):
        raise TypeError("Invalid tensor audit bundle")

    if bundle.preprocessing != PREPROCESSING:
        raise ValueError("Unexpected preprocessing contract")

    record = bundle.local_record

    local_decision = verify_local_observation_instruction(
        record
    )

    if not local_decision["local_instruction_consistency"]:
        raise ValueError("Local instruction consistency failed")

    if (
        bundle.metadata_sha256 !=
        record.metadata_audit.problem_info_sha256
    ):
        raise ValueError("Instruction metadata digest mismatch")

    if set(bundle.observations) != ALLOWED_KEYS:
        raise ValueError("Unexpected policy observation fields")

    observed_hash = tensor_fingerprint(
        bundle.observations
    )

    if observed_hash != bundle.tensor_sha256:
        raise ValueError("Model tensor fingerprint mismatch")

    expected_from_record = _build_observation_tensors(record)

    if tensor_fingerprint(
        expected_from_record
    ) != bundle.tensor_sha256:
        raise ValueError("Record-to-tensor mismatch")

    for key in ALLOWED_KEYS:
        if not torch.equal(
            bundle.observations[key],
            expected_from_record[key],
        ):
            raise ValueError("Model tensor differs from record")

    receipt = record.source_receipt

    fresh = read_bound_policy_observations(
        receipt.task_file,
        receipt.episode_id,
        receipt.timestep,
    )

    if fresh.source_receipt != receipt:
        raise ValueError("Fresh source receipt mismatch")

    if fresh.metadata_sha256 != bundle.metadata_sha256:
        raise ValueError("Fresh source metadata mismatch")

    if fresh.tensor_sha256 != bundle.tensor_sha256:
        raise ValueError("Fresh source tensor mismatch")

    for key in ALLOWED_KEYS:
        if not torch.equal(
            bundle.observations[key],
            fresh.observations[key],
        ):
            raise ValueError("Tensor differs from fresh HDF5 read")

    return {
        "observation_instruction_local_consistency": True,
        "record_to_tensor_continuity": True,
        "fresh_hdf5_tensor_continuity": True,
        "instruction_excluded_from_observation_dictionary": True,
        "independent_dataset_authenticated": False,
        "physical_capture_time_verified": False,
        "runtime_instruction_authenticated": False,
        "non_oracle_reasoning_generator_verified": False,
        "adapter_conditioning_authorized": False,
    }


def require_authorized_reasoning_input(bundle):
    """The present diagnostic contract never grants authorization."""

    if not isinstance(bundle, InstructionTensorAudit):
        raise TypeError("Invalid tensor audit bundle")

    raise PermissionError(
        "Local observation-instruction consistency cannot "
        "authorize runtime reasoning-conditioned inference"
    )
