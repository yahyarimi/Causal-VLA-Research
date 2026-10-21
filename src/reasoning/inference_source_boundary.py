"""Deny-by-default reasoning source boundary for SmolVLA.

This validates input structure only. It cannot prove that supplied
tensors originate from the current timestep or a trusted sensor.
No inference-time reasoning generator is approved by this module.
"""

from dataclasses import dataclass
from typing import Mapping

import torch


EXPECTED_KEYS = frozenset({
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
    "task",
})

REJECTED_REASON = (
    "No validated non-oracle reasoning generator is connected"
)


@dataclass(frozen=True)
class ReasoningSourceDecision:
    input_schema_verified: bool
    temporal_provenance_verified: bool
    reasoning_source_verified: bool
    adapter_conditioning_authorized: bool
    reasoning_ids: None
    status: str
    reason: str


class InferenceSourceBoundary:
    """Check policy input schema without inventing reasoning labels."""

    @staticmethod
    def audit_current_input_schema(batch: Mapping):
        if not isinstance(batch, Mapping):
            raise TypeError("Policy input must be a mapping")

        keys = set(batch)

        if keys != EXPECTED_KEYS:
            missing = sorted(EXPECTED_KEYS - keys)
            unexpected = sorted(keys - EXPECTED_KEYS)

            raise ValueError(
                f"Invalid input keys: missing={missing}, "
                f"unexpected={unexpected}"
            )

        state = batch["observation.state"]

        if not isinstance(state, torch.Tensor):
            raise TypeError("Robot state must be a tensor")

        if state.ndim != 2 or state.shape[1] < 1:
            raise ValueError("Robot state must have shape [B,D]")

        if not state.is_floating_point():
            raise TypeError("Robot state must be floating point")

        if not bool(torch.isfinite(state).all().item()):
            raise ValueError("Nonfinite robot state")

        batch_size = state.shape[0]

        if batch_size < 1:
            raise ValueError("Empty batch")

        for key in (
            "observation.images.image",
            "observation.images.image2",
        ):
            image = batch[key]

            if not isinstance(image, torch.Tensor):
                raise TypeError(f"{key} must be a tensor")

            if (
                image.ndim != 4
                or image.shape[0] != batch_size
                or image.shape[1] != 3
                or min(image.shape[2:]) < 1
            ):
                raise ValueError(
                    f"Invalid image dimensions for {key}"
                )

            if not image.is_floating_point():
                raise TypeError(f"{key} must be floating point")

            if not bool(torch.isfinite(image).all().item()):
                raise ValueError(f"Nonfinite image: {key}")

        task = batch["task"]

        if (
            not isinstance(task, list)
            or len(task) != batch_size
            or not all(
                isinstance(text, str) and bool(text.strip())
                for text in task
            )
        ):
            raise ValueError("Invalid task instruction batch")

        # Shape/value checks cannot authenticate sensor provenance,
        # temporal alignment, or the origin of task instructions.
        return ReasoningSourceDecision(
            input_schema_verified=True,
            temporal_provenance_verified=False,
            reasoning_source_verified=False,
            adapter_conditioning_authorized=False,
            reasoning_ids=None,
            status="ABSTAIN_UNVERIFIED_REASONING_SOURCE",
            reason=REJECTED_REASON,
        )

    @classmethod
    def require_reasoning_conditioning(cls, batch, reasoning_ids=None):
        cls.audit_current_input_schema(batch)

        if reasoning_ids is not None:
            raise PermissionError(
                "Externally supplied reasoning IDs are not approved "
                "for inference-time adapter conditioning"
            )

        raise PermissionError(
            "Adapter conditioning denied: no validated non-oracle "
            "reasoning generator is available"
        )
