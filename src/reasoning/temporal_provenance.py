"""Self-attested temporal consistency checks for candidate policy inputs.

Matching metadata and hashes do NOT authenticate capture origin,
physical timestep, or inference-time reasoning provenance.
Adapter conditioning remains unauthorized.
"""

from dataclasses import dataclass
from hashlib import sha256
import json

import torch

from src.reasoning.inference_source_boundary import (
    EXPECTED_KEYS,
    InferenceSourceBoundary,
)


@dataclass(frozen=True)
class ClaimedInputStamp:
    role: str
    episode_id: str
    timestep: int
    payload_sha256: str


@dataclass(frozen=True)
class TemporalAuditDecision:
    schema_verified: bool
    declared_alignment_consistent: bool
    payload_integrity_consistent: bool
    sensor_origin_authenticated: bool
    actual_timestep_verified: bool
    reasoning_source_verified: bool
    adapter_conditioning_authorized: bool


class TemporalProvenanceBoundary:
    """Fail-closed checks of supplied, unauthenticated frame claims."""

    @staticmethod
    def payload_digest(role, value):
        if role not in EXPECTED_KEYS:
            raise ValueError("Unknown policy input role")

        digest = sha256()
        digest.update(role.encode("utf-8"))

        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()

            digest.update(str(tensor.dtype).encode())
            digest.update(
                json.dumps(list(tensor.shape)).encode()
            )
            digest.update(tensor.numpy().tobytes())

        elif role == "task" and isinstance(value, list):
            digest.update(
                json.dumps(
                    value,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            )

        else:
            raise TypeError("Unsupported policy payload type")

        return digest.hexdigest()

    @classmethod
    def make_untrusted_claims(
        cls, batch, *, episode_id, timestep
    ):
        """Produce self-attested stamps for diagnostic testing only."""

        InferenceSourceBoundary.audit_current_input_schema(batch)
        cls.validate_identity(episode_id, timestep)

        return {
            role: ClaimedInputStamp(
                role=role,
                episode_id=episode_id,
                timestep=timestep,
                payload_sha256=cls.payload_digest(
                    role, batch[role]
                ),
            )
            for role in sorted(EXPECTED_KEYS)
        }

    @staticmethod
    def validate_identity(episode_id, timestep):
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("Invalid episode identity")

        if type(timestep) is not int or timestep < 0:
            raise ValueError("Timestep must be a nonnegative integer")

    @classmethod
    def audit_declared_alignment(
        cls,
        batch,
        stamps,
        *,
        claimed_episode_id,
        claimed_timestep,
    ):
        """Audit consistency, never authenticate external metadata."""

        InferenceSourceBoundary.audit_current_input_schema(batch)
        cls.validate_identity(
            claimed_episode_id, claimed_timestep
        )

        if not isinstance(stamps, dict):
            raise TypeError("Stamps must be a dictionary")

        if set(stamps) != EXPECTED_KEYS:
            raise ValueError("Missing or unexpected stamps")

        for role in sorted(EXPECTED_KEYS):
            stamp = stamps[role]

            if not isinstance(stamp, ClaimedInputStamp):
                raise TypeError("Invalid stamp type")

            if stamp.role != role:
                raise ValueError("Input-role mismatch")

            cls.validate_identity(
                stamp.episode_id, stamp.timestep
            )

            if stamp.episode_id != claimed_episode_id:
                raise ValueError("Cross-episode input mismatch")

            if stamp.timestep != claimed_timestep:
                raise ValueError(
                    "Stale, future, or misaligned input claim"
                )

            actual_hash = cls.payload_digest(
                role, batch[role]
            )

            if stamp.payload_sha256 != actual_hash:
                raise ValueError("Input payload fingerprint mismatch")

        return TemporalAuditDecision(
            schema_verified=True,
            declared_alignment_consistent=True,
            payload_integrity_consistent=True,
            sensor_origin_authenticated=False,
            actual_timestep_verified=False,
            reasoning_source_verified=False,
            adapter_conditioning_authorized=False,
        )

    @classmethod
    def require_authorized_reasoning(
        cls,
        batch,
        stamps,
        *,
        claimed_episode_id,
        claimed_timestep,
        reasoning_ids=None,
    ):
        cls.audit_declared_alignment(
            batch,
            stamps,
            claimed_episode_id=claimed_episode_id,
            claimed_timestep=claimed_timestep,
        )

        raise PermissionError(
            "Temporal metadata is self-attested; no validated "
            "non-oracle reasoning source is authorized"
        )
