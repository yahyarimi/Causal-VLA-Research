"""Local instruction-provenance contract for research diagnostics.

This module validates consistency with a locally reread HDF5
observation. It does not authenticate external instruction
origin, physical capture time, robot runtime intent, or
reasoning-conditioned adapter inference.

A matching text string or caller-generated SHA-256 is not
independent provenance evidence.
"""

from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest

from src.reasoning.bound_instruction_contract import (
    LocalObservationInstructionRecord,
    verify_local_observation_instruction,
)


LOCAL_SOURCE = "local_hdf5_metadata"

SOURCE_CLASSES = frozenset({
    "caller_supplied_text",
    "local_hdf5_metadata",
    "offline_approved_annotation",
    "externally_authenticated_source",
    "current_runtime_instruction",
})


@dataclass(frozen=True)
class LocalInstructionProvenanceClaim:
    source_class: str
    episode_id: str
    timestep: int
    instruction: str
    instruction_sha256: str
    observation_sha256: str
    local_binding_sha256: str
    claimed_runtime_authenticated: bool = False
    external_attestation: str | None = None
    reasoning_labels: object | None = None


@dataclass(frozen=True)
class InstructionProvenanceDecision:
    local_instruction_consistent: bool
    local_observation_consistent: bool
    episode_timestep_consistent: bool
    local_binding_consistent: bool
    external_origin_authenticated: bool
    runtime_instruction_authenticated: bool
    reasoning_source_verified: bool
    adapter_conditioning_authorized: bool
    status: str


def _require_local_record(record):
    if not isinstance(
        record,
        LocalObservationInstructionRecord,
    ):
        raise TypeError(
            "Expected a local observation-instruction record"
        )

    result = verify_local_observation_instruction(record)

    if (
        result["local_instruction_consistency"] is not True
        or result["local_observation_consistency"] is not True
    ):
        raise ValueError(
            "Local observation-instruction continuity failed"
        )

    if (
        result["runtime_instruction_authenticated"] is not False
        or result["adapter_conditioning_authorized"] is not False
    ):
        raise PermissionError(
            "Local record cannot authorize runtime inference"
        )

    if (
        record.metadata_audit.runtime_instruction_authenticated
        is not False
        or record.metadata_audit.policy_instruction_authorized
        is not False
    ):
        raise PermissionError(
            "Local metadata cannot self-authorize inference"
        )

    if (
        record.source_receipt.reasoning_conditioning_authorized
        is not False
    ):
        raise PermissionError(
            "Source receipt cannot self-authorize conditioning"
        )

    return record


def build_local_diagnostic_claim(record):
    """Describe local metadata without conferring runtime trust."""
    record = _require_local_record(record)

    instruction = record.metadata_audit.language_instruction

    return LocalInstructionProvenanceClaim(
        source_class=LOCAL_SOURCE,
        episode_id=record.source_receipt.episode_id,
        timestep=record.source_receipt.timestep,
        instruction=instruction,
        instruction_sha256=sha256(
            instruction.encode("utf-8")
        ).hexdigest(),
        observation_sha256=(
            record.source_receipt.observation_sha256
        ),
        local_binding_sha256=record.local_binding_sha256,
    )


def audit_local_instruction_claim(record, claim):
    """Check local consistency; never authenticate runtime origin."""

    if not isinstance(
        claim,
        LocalInstructionProvenanceClaim,
    ):
        raise TypeError("Invalid instruction provenance claim")

    if type(claim.source_class) is not str:
        raise TypeError("Invalid instruction source class")

    if claim.source_class not in SOURCE_CLASSES:
        raise ValueError("Unknown instruction source class")

    if claim.source_class != LOCAL_SOURCE:
        raise PermissionError(
            "External, offline, and caller-selected source classes "
            "cannot be upgraded into local source evidence"
        )

    if claim.claimed_runtime_authenticated is not False:
        raise PermissionError(
            "Caller-attested runtime authentication is forbidden"
        )

    if claim.external_attestation is not None:
        raise PermissionError(
            "Unverified external attestations are not accepted"
        )

    if claim.reasoning_labels is not None:
        raise PermissionError(
            "Offline or gold reasoning labels cannot enter this "
            "instruction contract"
        )

    if type(claim.episode_id) is not str:
        raise TypeError("Episode identity must be text")

    if type(claim.timestep) is not int:
        raise TypeError("Timestep must be an integer")

    if type(claim.instruction) is not str:
        raise TypeError("Instruction must be text")

    for name in (
        "instruction_sha256",
        "observation_sha256",
        "local_binding_sha256",
    ):
        if type(getattr(claim, name)) is not str:
            raise TypeError(f"Invalid fingerprint type: {name}")

    record = _require_local_record(record)

    expected = {
        "episode_id": record.source_receipt.episode_id,
        "timestep": record.source_receipt.timestep,
        "instruction": record.metadata_audit.language_instruction,
        "instruction_sha256": sha256(
            record.metadata_audit.language_instruction.encode(
                "utf-8"
            )
        ).hexdigest(),
        "observation_sha256": (
            record.source_receipt.observation_sha256
        ),
        "local_binding_sha256": (
            record.local_binding_sha256
        ),
    }

    for name, value in expected.items():
        supplied = getattr(claim, name)

        if type(supplied) is not type(value):
            raise TypeError(f"Invalid claim type: {name}")

        if isinstance(value, str):
            same = compare_digest(supplied, value)
        else:
            same = supplied == value

        if not same:
            raise ValueError(
                f"Local instruction claim mismatch: {name}"
            )

    return InstructionProvenanceDecision(
        local_instruction_consistent=True,
        local_observation_consistent=True,
        episode_timestep_consistent=True,
        local_binding_consistent=True,
        external_origin_authenticated=False,
        runtime_instruction_authenticated=False,
        reasoning_source_verified=False,
        adapter_conditioning_authorized=False,
        status="LOCAL_CONSISTENCY_ONLY_RUNTIME_UNVERIFIED",
    )


def require_authenticated_runtime_instruction(record, claim):
    """Fail closed; no trusted runtime acquisition bridge exists."""
    audit_local_instruction_claim(record, claim)

    raise PermissionError(
        "Runtime instruction denied: local HDF5 consistency "
        "does not establish independently authenticated "
        "instruction acquisition"
    )
