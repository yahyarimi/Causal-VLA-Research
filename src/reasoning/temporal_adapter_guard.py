"""Fail-closed temporal adapter guard.

Self-attested temporal metadata cannot authorize adapter conditioning.
No validated non-oracle reasoning generator is currently available.
The historical direct prototype hook is not globally disabled.
"""

from contextlib import contextmanager

from src.reasoning.adapter_authorization import (
    AdapterAuthorizationBoundary,
)

from torch import nn

from src.reasoning.learned_state_adapter import ReasoningStateAdapter
from src.reasoning.temporal_provenance import TemporalProvenanceBoundary


@contextmanager
def guarded_temporal_adapter_injection(
    projection,
    adapter,
    policy_batch,
    stamps,
    *,
    claimed_episode_id,
    claimed_timestep,
    reasoning_ids=None,
):
    if not isinstance(projection, nn.Module):
        raise TypeError("Projection must be a torch module")

    if not isinstance(adapter, ReasoningStateAdapter):
        raise TypeError("Unexpected adapter type")

    # Central policy denies before any adapter hook can be installed.
    AdapterAuthorizationBoundary.require_authorized_injection(
        entrypoint="temporal_guard",
        state_projection=projection,
        adapter=adapter,
        reasoning_ids=reasoning_ids,
    )

    # Existing temporal checks remain available for
    # independent provenance auditing.
    # All current temporal evidence is self-attested.
    # Authorization always fails, before installing any hook.
    TemporalProvenanceBoundary.require_authorized_reasoning(
        policy_batch,
        stamps,
        claimed_episode_id=claimed_episode_id,
        claimed_timestep=claimed_timestep,
        reasoning_ids=reasoning_ids,
    )

    # Additional fail-closed boundary if authorization code changes.
    raise PermissionError(
        "No reviewed temporal adapter integration is authorized"
    )

    yield
