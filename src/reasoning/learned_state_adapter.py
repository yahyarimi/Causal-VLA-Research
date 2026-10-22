"""
Prototype: separately trainable reasoning-state adapter.

This module does not load SmolVLA or modify third-party source.

Five categorical reasoning-field IDs are encoded independently and
projected into the existing state-conditioning hidden dimension.

The zero-initialized final projection preserves the baseline output
before adapter training.

The forward hook is a bounded integration prototype, not the final
production training interface.
"""

from contextlib import contextmanager

import torch
from torch import nn

from src.reasoning.adapter_authorization import (
    AdapterAuthorizationBoundary,
)


class ReasoningStateAdapter(nn.Module):
    """Encode five reasoning fields into one conditioning vector."""

    def __init__(
        self,
        vocab_sizes: tuple[int, int, int, int, int],
        hidden_size: int,
        embedding_dim: int = 16,
    ):
        super().__init__()

        if len(vocab_sizes) != 5:
            raise ValueError("Exactly five reasoning vocabularies required.")

        if any(size < 1 for size in vocab_sizes):
            raise ValueError("Vocabulary sizes must be positive.")

        if hidden_size < 1 or embedding_dim < 1:
            raise ValueError("Embedding dimensions must be positive.")

        self.vocab_sizes = tuple(int(size) for size in vocab_sizes)
        self.hidden_size = int(hidden_size)

        self.field_embeddings = nn.ModuleList(
            nn.Embedding(size, embedding_dim)
            for size in self.vocab_sizes
        )

        self.projector = nn.Sequential(
            nn.LayerNorm(5 * embedding_dim),
            nn.Linear(5 * embedding_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        # Identity-preserving initialization: delta(r) = 0.
        nn.init.zeros_(self.projector[-1].weight)
        nn.init.zeros_(self.projector[-1].bias)

    def forward(self, reasoning_ids: torch.Tensor) -> torch.Tensor:
        if reasoning_ids.ndim != 2 or reasoning_ids.shape[1] != 5:
            raise ValueError(
                "reasoning_ids must have shape [batch_size, 5]."
            )

        if reasoning_ids.dtype != torch.long:
            raise TypeError("reasoning_ids must use torch.long.")

        embeddings = []

        for field_index, layer in enumerate(self.field_embeddings):
            ids = reasoning_ids[:, field_index]

            if torch.any(ids < 0).item():
                raise ValueError("Negative reasoning-field ID.")

            if torch.any(ids >= self.vocab_sizes[field_index]).item():
                raise ValueError("Reasoning-field ID exceeds vocabulary.")

            embeddings.append(layer(ids))

        combined = torch.cat(embeddings, dim=-1)

        return self.projector(combined)


@contextmanager
def inject_reasoning_at_state_projection(
    state_projection: nn.Module,
    adapter: ReasoningStateAdapter,
    reasoning_ids: torch.Tensor,
):
    """
    Temporarily inject adapter output into a [B,H] state projection.

    The hook is removed even if the forward pass raises an exception.
    No global policy modifications are retained after the context exits.
    """

    # Day 30: deny before registering any forward hook.
    # Historical diagnostic code remains below for audit,
    # but cannot be entered through this public interface.
    AdapterAuthorizationBoundary.require_authorized_injection(
        entrypoint="historical_direct",
        state_projection=state_projection,
        adapter=adapter,
        reasoning_ids=reasoning_ids,
    )

    # Independent fallback if the central policy is changed.
    raise PermissionError(
        "Historical direct adapter injection is not authorized"
    )

    calls = {"count": 0}

    def conditioning_hook(module, inputs, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError("State projection must return a tensor.")

        if output.ndim != 2:
            raise ValueError(
                "Prototype requires a [batch_size, hidden_size] "
                "state projection."
            )

        if output.shape[0] != reasoning_ids.shape[0]:
            raise ValueError("Reasoning and state batch sizes differ.")

        if output.shape[1] != adapter.hidden_size:
            raise ValueError("Adapter/state hidden dimensions differ.")

        if output.device != reasoning_ids.device:
            raise ValueError("Reasoning IDs and state are on different devices.")

        delta = adapter(reasoning_ids)

        delta = delta.to(dtype=output.dtype)

        calls["count"] += 1

        return output + delta

    handle = state_projection.register_forward_hook(conditioning_hook)

    try:
        yield calls
    finally:
        handle.remove()
