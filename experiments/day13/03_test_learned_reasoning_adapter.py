"""
September 28 — Block 3.

Synthetic interface and gradient test.
Not a real SmolVLA training run or robotics evaluation.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
    inject_reasoning_at_state_projection,
)

OUT = ROOT / "outputs/day13"
OUT.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)

# Small synthetic stand-ins for the pretrained state projection
# and downstream action-prediction pathway.
state_proj = nn.Linear(8, 64)
action_head = nn.Linear(64, 7)

for module in (state_proj, action_head):
    module.requires_grad_(False)

adapter = ReasoningStateAdapter(
    vocab_sizes=(3, 3, 3, 3, 3),
    hidden_size=64,
    embedding_dim=16,
)

state = torch.randn(1, 8).repeat(4, 1)

reasoning_ids = torch.tensor(
    [
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
    ],
    dtype=torch.long,
)

targets = torch.tensor(
    [
        [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
    ],
    dtype=torch.float32,
)

baseline = action_head(state_proj(state))

with inject_reasoning_at_state_projection(
    state_proj, adapter, reasoning_ids
) as initial_calls:
    initial = action_head(state_proj(state))

assert initial_calls["count"] == 1

# An untrained adapter must reproduce the frozen baseline.
assert torch.equal(initial, baseline)

print("PASS: zero-initialized adapter preserves the baseline")

optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.003)

first_grad_norm = None
losses = []

for step in range(30):
    optimizer.zero_grad(set_to_none=True)

    with inject_reasoning_at_state_projection(
        state_proj, adapter, reasoning_ids
    ) as calls:
        predicted = action_head(state_proj(state))

    assert calls["count"] == 1

    loss = F.mse_loss(predicted, targets)
    assert torch.isfinite(loss)

    loss.backward()

    last_weight = adapter.projector[-1].weight
    assert last_weight.grad is not None

    grad_norm = float(last_weight.grad.norm().item())
    assert grad_norm > 0
    assert torch.isfinite(last_weight.grad).all().item()

    if first_grad_norm is None:
        first_grad_norm = grad_norm

    # The synthetic pretrained stand-ins must remain frozen.
    assert all(
        parameter.grad is None
        for parameter in state_proj.parameters()
    )

    assert all(
        parameter.grad is None
        for parameter in action_head.parameters()
    )

    optimizer.step()

    losses.append(float(loss.detach().item()))

with torch.no_grad():
    with inject_reasoning_at_state_projection(
        state_proj, adapter, reasoning_ids
    ) as final_calls:
        final = action_head(state_proj(state))

    assert final_calls["count"] == 1
    assert final.shape == (4, 7)

    # All rows have identical robot states but differing reasoning IDs.
    reasoning_response = float(
        torch.linalg.vector_norm(final[0] - final[1]).item()
    )

    assert reasoning_response > 1e-7

    with inject_reasoning_at_state_projection(
        state_proj, adapter, reasoning_ids
    ):
        repeated = action_head(state_proj(state))

    assert torch.equal(final, repeated)

    # The hook must have been removed and the original base unchanged.
    restored_baseline = action_head(state_proj(state))
    assert torch.equal(restored_baseline, baseline)

print("PASS: adapter parameters receive finite, nonzero gradients")
print("PASS: frozen base-model parameters receive no gradients")
print("PASS: different reasoning IDs can influence downstream output")
print("PASS: fixed inputs produce exactly repeated outputs")
print("PASS: hook removal restores the original baseline")

report = {
    "date": "2026-09-28",
    "block": 3,
    "test_type": "synthetic_adapter_interface",
    "actual_smolvla_checkpoint_loaded": False,
    "actual_smolvla_inferences": 0,
    "simulator_actions": 0,
    "synthetic_training_steps": len(losses),
    "input_fields": 5,
    "hidden_size": 64,
    "output_size": 7,
    "initial_identity_verified": True,
    "first_adapter_gradient_norm": first_grad_norm,
    "initial_loss": losses[0],
    "final_loss": losses[-1],
    "reasoning_conditioned_output_difference": reasoning_response,
    "frozen_base_gradients_absent": True,
    "exact_repetition_verified": True,
    "hook_cleanup_verified": True,
}

path = OUT / "04_learned_adapter_synthetic_test.json"

path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print()
print("First adapter gradient norm:", first_grad_norm)
print("Initial synthetic loss:", losses[0])
print("Final synthetic loss:", losses[-1])
print("Reasoning-conditioned output L2:", reasoning_response)
print("Saved:", path.relative_to(ROOT))
print("LEARNED ADAPTER SYNTHETIC TEST: PASS")
