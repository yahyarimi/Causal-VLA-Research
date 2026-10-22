"""Central fail-closed adapter authorization boundary.

Current policy: no reasoning-conditioned adapter injection
is authorized through the reviewed research interfaces.

Local hashes, offline labels, task text, and caller-supplied
reasoning IDs do not grant authorization.

This is not a global restriction on arbitrary PyTorch hooks
or on code capable of monkey-patching the implementation.
"""

import torch
from torch import nn


class AdapterAuthorizationBoundary:
    """Single deny-by-default entry point for reviewed interfaces."""

    ENTRYPOINTS = frozenset({
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    })

    @staticmethod
    def require_authorized_injection(
        *,
        entrypoint,
        state_projection,
        adapter,
        reasoning_ids=None,
    ):
        if entrypoint not in AdapterAuthorizationBoundary.ENTRYPOINTS:
            raise ValueError(
                "Unknown adapter-injection entry point"
            )

        if not isinstance(state_projection, nn.Module):
            raise TypeError(
                "State projection must be a torch module"
            )

        if not isinstance(adapter, nn.Module):
            raise TypeError(
                "Reasoning adapter must be a torch module"
            )

        if (
            reasoning_ids is not None
            and not isinstance(reasoning_ids, torch.Tensor)
        ):
            raise TypeError(
                "Reasoning IDs must be a tensor or None"
            )

        raise PermissionError(
            "Adapter injection denied: no authenticated "
            "runtime instruction, validated non-oracle "
            "reasoning source, and reviewed integration exist"
        )
