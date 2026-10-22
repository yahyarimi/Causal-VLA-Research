"""Instruction acquisition evidence boundary.

Separates locally consistent LIBERO instruction metadata
from independently authenticated instruction acquisition.

This implementation has no independently operated issuer,
trust-anchor store, signed transport, secure session state,
or trusted replay cache.

Caller-controlled assertions cannot supply those missing
security properties. All runtime authentication and
adapter authorization requests are denied.
"""

from dataclasses import dataclass

from src.reasoning.bound_instruction_contract import (
    LocalObservationInstructionRecord,
)
from src.reasoning.runtime_instruction_provenance import (
    LocalInstructionProvenanceClaim,
    build_local_diagnostic_claim,
    audit_local_instruction_claim,
)


UNVERIFIED_AUTHENTICATION_FIELDS = (
    "issuer_id",
    "session_id",
    "issuer_public_key",
    "signature",
    "nonce",
    "issued_at",
    "expires_at",
    "authentication_method",
)


@dataclass(frozen=True)
class InstructionAcquisitionClaim:
    """Untrusted acquisition claim; never a credential."""

    local_claim: LocalInstructionProvenanceClaim

    issuer_id: str | None = None
    session_id: str | None = None
    issuer_public_key: str | None = None
    signature: str | None = None
    nonce: str | None = None
    issued_at: str | None = None
    expires_at: str | None = None
    authentication_method: str | None = None

    asserted_runtime_authenticated: bool = False
    asserted_fresh: bool = False
    asserted_replay_free: bool = False

    offline_gold_reasoning: object | None = None


@dataclass(frozen=True)
class AcquisitionEvidenceDecision:
    local_instruction_consistent: bool
    local_observation_consistent: bool
    episode_timestep_locally_consistent: bool
    local_binding_consistent: bool

    external_issuer_authenticated: bool
    independently_managed_trust_anchor_verified: bool
    trusted_session_binding_verified: bool
    trusted_freshness_verified: bool
    trusted_replay_protection_verified: bool
    runtime_instruction_authenticated: bool

    non_oracle_reasoning_source_verified: bool
    adapter_conditioning_authorized: bool
    status: str


def build_untrusted_local_acquisition_claim(record):
    """Build a diagnostic claim from local HDF5 metadata."""

    if not isinstance(
        record,
        LocalObservationInstructionRecord,
    ):
        raise TypeError(
            "Expected local observation-instruction record"
        )

    return InstructionAcquisitionClaim(
        local_claim=build_local_diagnostic_claim(record),
    )


def audit_untrusted_acquisition_claim(record, claim):
    """Verify local consistency without granting external trust."""

    if not isinstance(
        claim,
        InstructionAcquisitionClaim,
    ):
        raise TypeError(
            "Expected InstructionAcquisitionClaim"
        )

    if not isinstance(
        claim.local_claim,
        LocalInstructionProvenanceClaim,
    ):
        raise TypeError(
            "Invalid embedded local instruction claim"
        )

    for field in UNVERIFIED_AUTHENTICATION_FIELDS:
        if getattr(claim, field) is not None:
            raise PermissionError(
                "Unverified acquisition evidence rejected: "
                + field
            )

    for field in (
        "asserted_runtime_authenticated",
        "asserted_fresh",
        "asserted_replay_free",
    ):
        if getattr(claim, field) is not False:
            raise PermissionError(
                "Caller-provided trust assertion rejected: "
                + field
            )

    if claim.offline_gold_reasoning is not None:
        raise PermissionError(
            "Offline gold reasoning cannot establish "
            "instruction acquisition trust"
        )

    result = audit_local_instruction_claim(
        record,
        claim.local_claim,
    )

    if (
        result.local_instruction_consistent is not True
        or result.local_observation_consistent is not True
        or result.episode_timestep_consistent is not True
        or result.local_binding_consistent is not True
    ):
        raise ValueError(
            "Local instruction continuity is incomplete"
        )

    if (
        result.runtime_instruction_authenticated is not False
        or result.adapter_conditioning_authorized is not False
    ):
        raise PermissionError(
            "Local provenance must not authorize runtime use"
        )

    return AcquisitionEvidenceDecision(
        local_instruction_consistent=True,
        local_observation_consistent=True,
        episode_timestep_locally_consistent=True,
        local_binding_consistent=True,

        external_issuer_authenticated=False,
        independently_managed_trust_anchor_verified=False,
        trusted_session_binding_verified=False,
        trusted_freshness_verified=False,
        trusted_replay_protection_verified=False,
        runtime_instruction_authenticated=False,

        non_oracle_reasoning_source_verified=False,
        adapter_conditioning_authorized=False,
        status="LOCAL_DIAGNOSTIC_ONLY_NO_TRUSTED_ACQUISITION",
    )


def require_authenticated_instruction_acquisition(record, claim):
    """Fail closed: independently trusted acquisition is absent."""

    audit_untrusted_acquisition_claim(record, claim)

    raise PermissionError(
        "Authenticated instruction acquisition denied: "
        "no independently verified issuer, trust anchor, "
        "session binding, or freshness/replay protection"
    )
