"""Diagnostic non-oracle reasoning-source boundary.

A locally consistent LIBERO demonstration record does NOT
establish live causal availability, trusted instruction
acquisition, or existence of a non-oracle generator.

This module contains no reasoning-generation algorithm.
It must not produce reasoning tokens or authorize adapter
conditioning from caller-controlled source assertions.
"""

from dataclasses import dataclass

from src.reasoning.bound_instruction_contract import (
    LocalObservationInstructionRecord,
)

from src.reasoning.instruction_acquisition_evidence import (
    InstructionAcquisitionClaim,
    build_untrusted_local_acquisition_claim,
    audit_untrusted_acquisition_claim,
)


DIAGNOSTIC_ORIGIN = (
    "descriptor_bound_local_libero_hdf5_diagnostic"
)

EXPECTED_OBSERVATION_FIELDS = (
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
)

UNTRUSTED_REASONING_FIELDS = (
    "generator_output",
    "external_reasoning_ids",
    "offline_gold_reasoning",
    "expert_actions",
    "future_observations",
    "future_actions",
    "success_feedback",
    "evaluation_metrics",
    "prior_history",
    "external_task_instruction",
    "claimed_generator_name",
    "claimed_checkpoint_path",
    "claimed_input_timestamp",
    "claimed_authenticated_session",
    "claimed_issuer_signature",
    "model_reasoning_logits",
)

UNVERIFIED_ASSERTIONS = (
    "asserted_non_oracle_generator",
    "asserted_causally_available",
    "asserted_runtime_authenticated",
    "asserted_oracle_free",
    "asserted_adapter_authorized",
)


@dataclass(frozen=True)
class DiagnosticReasoningSourceClaim:
    acquisition_claim: InstructionAcquisitionClaim

    origin_kind: str
    episode_id: str
    timestep: int

    instruction_sha256: str
    observation_sha256: str
    local_binding_sha256: str

    observation_fields: tuple[str, ...]

    generator_output: object | None = None
    external_reasoning_ids: object | None = None
    offline_gold_reasoning: object | None = None
    expert_actions: object | None = None
    future_observations: object | None = None
    future_actions: object | None = None
    success_feedback: object | None = None
    evaluation_metrics: object | None = None
    prior_history: object | None = None
    external_task_instruction: object | None = None
    claimed_generator_name: object | None = None
    claimed_checkpoint_path: object | None = None
    claimed_input_timestamp: object | None = None
    claimed_authenticated_session: object | None = None
    claimed_issuer_signature: object | None = None
    model_reasoning_logits: object | None = None

    asserted_non_oracle_generator: bool = False
    asserted_causally_available: bool = False
    asserted_runtime_authenticated: bool = False
    asserted_oracle_free: bool = False
    asserted_adapter_authorized: bool = False


@dataclass(frozen=True)
class DiagnosticReasoningSourceDecision:
    local_instruction_consistent: bool
    local_observation_consistent: bool
    local_episode_timestep_consistent: bool
    local_binding_consistent: bool

    live_causal_availability_verified: bool
    runtime_instruction_authenticated: bool
    non_oracle_generator_verified: bool
    oracle_free_runtime_dataflow_verified: bool
    generated_reasoning_verified: bool
    adapter_conditioning_authorized: bool

    status: str


def build_local_diagnostic_reasoning_claim(record):
    """Build a non-authoritative claim from a local record."""

    if not isinstance(
        record,
        LocalObservationInstructionRecord,
    ):
        raise TypeError(
            "Expected LocalObservationInstructionRecord"
        )

    acquisition = build_untrusted_local_acquisition_claim(
        record
    )

    local = acquisition.local_claim

    return DiagnosticReasoningSourceClaim(
        acquisition_claim=acquisition,
        origin_kind=DIAGNOSTIC_ORIGIN,
        episode_id=local.episode_id,
        timestep=local.timestep,
        instruction_sha256=local.instruction_sha256,
        observation_sha256=local.observation_sha256,
        local_binding_sha256=local.local_binding_sha256,
        observation_fields=EXPECTED_OBSERVATION_FIELDS,
    )


def audit_local_diagnostic_reasoning_source(record, claim):
    """Check local source consistency only.

    Never authenticate a live instruction, verify a generator,
    create reasoning IDs, or authorize reasoning conditioning.
    """

    if not isinstance(
        claim,
        DiagnosticReasoningSourceClaim,
    ):
        raise TypeError(
            "Expected DiagnosticReasoningSourceClaim"
        )

    if not isinstance(
        claim.acquisition_claim,
        InstructionAcquisitionClaim,
    ):
        raise TypeError(
            "Invalid embedded acquisition claim"
        )

    if claim.origin_kind != DIAGNOSTIC_ORIGIN:
        raise PermissionError(
            "Unsupported reasoning-source origin"
        )

    for field in UNTRUSTED_REASONING_FIELDS:
        if getattr(claim, field) is not None:
            raise PermissionError(
                "Unverified reasoning input rejected: " + field
            )

    for field in UNVERIFIED_ASSERTIONS:
        if getattr(claim, field) is not False:
            raise PermissionError(
                "Unverified reasoning assertion rejected: " + field
            )

    acquisition_decision = audit_untrusted_acquisition_claim(
        record,
        claim.acquisition_claim,
    )

    local = claim.acquisition_claim.local_claim

    if (
        claim.episode_id != local.episode_id
        or type(claim.timestep) is not int
        or claim.timestep != local.timestep
    ):
        raise ValueError(
            "Reasoning-source episode/timestep mismatch"
        )

    for field in (
        "instruction_sha256",
        "observation_sha256",
        "local_binding_sha256",
    ):
        if getattr(claim, field) != getattr(local, field):
            raise ValueError(
                "Reasoning-source fingerprint mismatch: " + field
            )

    if (
        type(claim.observation_fields) is not tuple
        or claim.observation_fields !=
        EXPECTED_OBSERVATION_FIELDS
    ):
        raise ValueError(
            "Unexpected reasoning-source observation fields"
        )

    if not (
        acquisition_decision.local_instruction_consistent
        and acquisition_decision.local_observation_consistent
        and acquisition_decision.episode_timestep_locally_consistent
        and acquisition_decision.local_binding_consistent
    ):
        raise PermissionError(
            "Local source consistency is incomplete"
        )

    if (
        acquisition_decision.runtime_instruction_authenticated
        is not False
        or acquisition_decision.adapter_conditioning_authorized
        is not False
    ):
        raise PermissionError(
            "Diagnostic acquisition cannot establish runtime trust"
        )

    return DiagnosticReasoningSourceDecision(
        local_instruction_consistent=True,
        local_observation_consistent=True,
        local_episode_timestep_consistent=True,
        local_binding_consistent=True,

        live_causal_availability_verified=False,
        runtime_instruction_authenticated=False,
        non_oracle_generator_verified=False,
        oracle_free_runtime_dataflow_verified=False,
        generated_reasoning_verified=False,
        adapter_conditioning_authorized=False,

        status="LOCAL_DIAGNOSTIC_ONLY_NO_NON_ORACLE_GENERATOR",
    )


def require_non_oracle_reasoning_source(record, claim):
    """Deny genuine reasoning use until independently verified."""

    audit_local_diagnostic_reasoning_source(record, claim)

    raise PermissionError(
        "Non-oracle reasoning source denied: "
        "no independently verified live causal input "
        "and no verified non-oracle generator"
    )


def require_reasoning_conditioning_from_source(record, claim):
    """Keep adapter authorization separate and fail-closed."""

    audit_local_diagnostic_reasoning_source(record, claim)

    raise PermissionError(
        "Reasoning conditioning denied: "
        "diagnostic local input cannot authorize an adapter"
    )
