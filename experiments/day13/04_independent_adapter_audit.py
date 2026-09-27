"""
September 28 — Independent reasoning-adapter audit.

CPU-only synthetic verification.
No pretrained SmolVLA checkpoint, actual robot action, or simulator.
"""

import hashlib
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

torch.manual_seed(20260928)
torch.set_num_threads(1)


def expect_error(name, function, error_type):
    try:
        function()
    except error_type:
        print(f"PASS rejected: {name}")
        return
    raise AssertionError(f"Invalid case accepted: {name}")


adapter = ReasoningStateAdapter(
    vocab_sizes=(2, 3, 2, 3, 2),
    hidden_size=32,
    embedding_dim=8,
)

# Validate input contract independently.
valid_ids = torch.tensor(
    [[0, 0, 0, 0, 0], [0, 1, 0, 0, 0]],
    dtype=torch.long,
)

expect_error(
    "incorrect field count",
    lambda: adapter(torch.zeros(2, 4, dtype=torch.long)),
    ValueError,
)

expect_error(
    "non-integer categorical IDs",
    lambda: adapter(valid_ids.float()),
    TypeError,
)

negative = valid_ids.clone()
negative[0, 0] = -1

expect_error(
    "negative category ID",
    lambda: adapter(negative),
    ValueError,
)

overflow = valid_ids.clone()
overflow[0, 1] = 3

expect_error(
    "out-of-range category ID",
    lambda: adapter(overflow),
    ValueError,
)

print("PASS: all four invalid reasoning inputs rejected")

state_projection = nn.Linear(8, 32)
action_head = nn.Linear(32, 7)

state_projection.requires_grad_(False)
action_head.requires_grad_(False)

frozen_modules = (state_projection, action_head)

frozen_snapshots = [
    parameter.detach().clone()
    for module in frozen_modules
    for parameter in module.parameters()
]

state = torch.randn(1, 8).expand(4, -1).clone()

ids = torch.tensor(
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
        [0.2, 0, 0, 0, 0, 0, 0],
        [0, 0.2, 0, 0, 0, 0, 0],
        [0, 0, 0.2, 0, 0, 0, 0],
        [0, 0, 0, 0.2, 0, 0, 0],
    ],
    dtype=torch.float32,
)

hook_count_initial = len(state_projection._forward_hooks)

with torch.no_grad():
    baseline = action_head(state_projection(state))

    with inject_reasoning_at_state_projection(
        state_projection, adapter, ids
    ) as calls:
        initial = action_head(state_projection(state))

    assert calls["count"] == 1
    assert torch.equal(initial, baseline)

assert len(state_projection._forward_hooks) == hook_count_initial
print("PASS: zero-initialized adapter preserves exact baseline")

# An exception inside the context must still remove the hook.
try:
    with inject_reasoning_at_state_projection(
        state_projection, adapter, ids
    ):
        raise RuntimeError("deliberate cleanup test")
except RuntimeError:
    pass

assert len(state_projection._forward_hooks) == hook_count_initial
print("PASS: hook removed after exception")

# A bad batch dimension must be rejected inside the hook,
# without leaving a registered hook behind.
try:
    with inject_reasoning_at_state_projection(
        state_projection, adapter, ids[:3]
    ):
        state_projection(state)
except ValueError:
    print("PASS rejected: reasoning/state batch mismatch")
else:
    raise AssertionError("Batch mismatch was accepted")

assert len(state_projection._forward_hooks) == hook_count_initial
print("PASS: hook removed after forward failure")

optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.003)

loss_history = []
first_last_layer_grad = None
later_embedding_grad = None

for step in range(40):
    optimizer.zero_grad(set_to_none=True)

    with inject_reasoning_at_state_projection(
        state_projection, adapter, ids
    ) as calls:
        predicted = action_head(state_projection(state))

    assert calls["count"] == 1
    assert len(state_projection._forward_hooks) == hook_count_initial

    loss = F.mse_loss(predicted, targets)
    assert torch.isfinite(loss).item()

    loss.backward()

    last_grad = adapter.projector[-1].weight.grad
    assert last_grad is not None
    assert torch.isfinite(last_grad).all().item()

    last_norm = float(last_grad.norm().item())
    assert last_norm > 0.0

    if step == 0:
        first_last_layer_grad = last_norm

    embedding_grads = [
        layer.weight.grad
        for layer in adapter.field_embeddings
    ]

    assert all(grad is not None for grad in embedding_grads)
    assert all(
        torch.isfinite(grad).all().item()
        for grad in embedding_grads
    )

    embedding_norm = sum(
        float(grad.norm().item())
        for grad in embedding_grads
    )

    if step >= 1 and embedding_norm > 0:
        later_embedding_grad = embedding_norm

    for module in frozen_modules:
        assert all(
            parameter.grad is None
            for parameter in module.parameters()
        )

    loss_history.append(float(loss.detach().item()))
    optimizer.step()

assert later_embedding_grad is not None
assert later_embedding_grad > 0

print("PASS: final projection receives gradients")
print("PASS: field embeddings receive gradients after initialization")
print("PASS: frozen downstream parameters receive no gradients")

with torch.no_grad():
    with inject_reasoning_at_state_projection(
        state_projection, adapter, ids
    ) as calls:
        result = action_head(state_projection(state))

    assert calls["count"] == 1
    assert result.shape == (4, 7)

    with inject_reasoning_at_state_projection(
        state_projection, adapter, ids
    ):
        repeated = action_head(state_projection(state))

    assert torch.equal(result, repeated)

    response_l2 = float(
        torch.linalg.vector_norm(result[0] - result[1]).item()
    )

    assert response_l2 > 1e-7

    restored = action_head(state_projection(state))
    assert torch.equal(restored, baseline)

assert len(state_projection._forward_hooks) == hook_count_initial

current_frozen = [
    parameter.detach()
    for module in frozen_modules
    for parameter in module.parameters()
]

assert all(
    torch.equal(before, after)
    for before, after in zip(
        frozen_snapshots, current_frozen, strict=True
    )
)

assert loss_history[-1] < loss_history[0]

print("PASS: reasoning ID produces nonzero downstream difference")
print("PASS: repeated conditioned outputs are identical")
print("PASS: original frozen parameter values are unchanged")
print("PASS: unhooked baseline is restored exactly")
print("PASS: synthetic optimization reduced loss")

# Inspect the actual pinned integration site without importing
# or loading its pretrained model.
model_source = (
    Path.home()
    / "msc_thesis/third_party/lerobot/src/lerobot/"
      "policies/smolvla/modeling_smolvla.py"
)

source_text = model_source.read_text(encoding="utf-8")

assert "state_emb = self.state_proj(state)" in source_text
assert source_text.count("self.embed_prefix(") >= 2

print("PASS: inspected SmolVLA source contains the proposed hook site")

adapter_source = ROOT / "src/reasoning/learned_state_adapter.py"

report = {
    "date": "2026-09-28",
    "test_type": "independent_synthetic_gradient_audit",
    "actual_smolvla_checkpoint_loaded": False,
    "actual_smolvla_inferences": 0,
    "simulator_actions": 0,
    "synthetic_training_steps": 40,
    "input_rejections": 4,
    "hook_cleanup_checks": 3,
    "first_last_projection_gradient_norm": first_last_layer_grad,
    "later_embedding_gradient_norm": later_embedding_grad,
    "first_synthetic_loss": loss_history[0],
    "last_synthetic_loss": loss_history[-1],
    "reasoning_response_l2": response_l2,
    "base_parameters_unchanged": True,
    "actual_model_source_sha256": hashlib.sha256(
        model_source.read_bytes()
    ).hexdigest(),
    "adapter_source_sha256": hashlib.sha256(
        adapter_source.read_bytes()
    ).hexdigest(),
}

output_path = OUT / "05_independent_adapter_audit.json"

output_path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print()
print("First final-projection gradient:", first_last_layer_grad)
print("Later embedding gradient:", later_embedding_grad)
print("Initial synthetic loss:", loss_history[0])
print("Final synthetic loss:", loss_history[-1])
print("Reasoning response L2:", response_l2)
print("INDEPENDENT ADAPTER AUDIT: PASS")
