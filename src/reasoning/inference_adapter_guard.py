"""Fail-closed inference adapter guard.

No non-oracle reasoning generator is currently approved.
This guard deliberately provides no authorization override.
It does not replace or disable direct access to the prototype
injection hook elsewhere in the repository.
"""

from contextlib import contextmanager

from src.reasoning.adapter_authorization import (
    AdapterAuthorizationBoundary,
)

from torch import nn

from src.reasoning.inference_source_boundary import (
    InferenceSourceBoundary,
)
from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
)


@contextmanager
def guarded_inference_adapter_injection(
    state_projection,
    adapter,
    policy_batch,
    *,
    reasoning_ids=None,
):
    if not isinstance(state_projection, nn.Module):
        raise TypeError("State projection must be a module")

    if not isinstance(adapter, ReasoningStateAdapter):
        raise TypeError("Expected ReasoningStateAdapter")

    # Central policy denies before any adapter hook can be installed.
    AdapterAuthorizationBoundary.require_authorized_injection(
        entrypoint="inference_guard",
        state_projection=state_projection,
        adapter=adapter,
        reasoning_ids=reasoning_ids,
    )

    # Additional historical source checks remain below.
    # No separate authorization override is introduced.
    # Authorization occurs before any forward hook is installed.
    InferenceSourceBoundary.require_reasoning_conditioning(
        policy_batch,
        reasoning_ids=reasoning_ids,
    )

    # There is currently no approved inference bridge.
    # If the boundary changes later, this guard still fails closed
    # until a separately reviewed integration is implemented.
    raise PermissionError(
        "No approved inference adapter integration exists"
    )

    yield
