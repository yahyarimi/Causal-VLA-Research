"""Day 23 Block 3: real checkpoint state-projection gradient diagnostic.

This is NOT a native action-loss gradient verification.
No optimizer or training step is performed.
"""

from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from safetensors import safe_open

from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
    inject_reasoning_at_state_projection,
)

CHECKPOINT = (
    Path.home()
    / "msc_thesis/checkpoints/smolvla_libero/model.safetensors"
)

def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()

section("DAY 23 BLOCK 3 — REAL STATE-PROJECTION GRADIENT TEST")

require(
    git("rev-parse", "--short", "HEAD") == "c7857b1",
    "Unexpected Git baseline",
)

require(
    git("branch", "--show-current") == "main",
    "Unexpected Git branch",
)

require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Git branches are not synchronized",
)

require(CHECKPOINT.is_file(), "Checkpoint weights missing")

print("PASS: verified Block 2 baseline")
print("PASS: real checkpoint exists")

section("1. READ ACTUAL PRETRAINED STATE-PROJECTION WEIGHTS")

with safe_open(str(CHECKPOINT), framework="pt", device="cpu") as f:
    keys = list(f.keys())

    matches = [
        key for key in keys
        if key.endswith("state_proj.weight")
    ]

    require(
        len(matches) == 1,
        "Expected exactly one state-projection weight tensor",
    )

    weight_key = matches[0]
    bias_key = weight_key.replace(".weight", ".bias")

    require(bias_key in keys, "State-projection bias missing")

    weight = f.get_tensor(weight_key).float().clone()
    bias = f.get_tensor(bias_key).float().clone()

require(weight.ndim == 2, "Invalid projection weight dimensions")
require(bias.shape == (weight.shape[0],), "Invalid projection bias")

out_features, in_features = weight.shape

print("Checkpoint weight key:", weight_key)
print("Checkpoint bias key:", bias_key)
print("Input features:", in_features)
print("Output features:", out_features)

require(out_features == 960, "Unexpected state-projection width")

section("2. RECONSTRUCT ONLY THE REAL FROZEN PROJECTION")

projection = nn.Linear(in_features, out_features)

with torch.no_grad():
    projection.weight.copy_(weight)
    projection.bias.copy_(bias)

projection.requires_grad_(False)
projection.eval()

weight_before = projection.weight.detach().clone()
bias_before = projection.bias.detach().clone()

require(
    torch.equal(projection.weight.detach(), weight),
    "Reconstructed projection weight mismatch",
)

require(
    torch.equal(projection.bias.detach(), bias),
    "Reconstructed projection bias mismatch",
)

print("PASS: actual pretrained projection weights reconstructed")
print("PASS: all projection parameters frozen")

section("3. INSTANTIATE EXISTING HISTORICAL ADAPTER")

torch.manual_seed(2303)

adapter = ReasoningStateAdapter(
    vocab_sizes=(2, 3, 2, 3, 2),
    hidden_size=out_features,
    embedding_dim=16,
)

adapter_total = sum(p.numel() for p in adapter.parameters())

require(adapter_total == 1000672, "Adapter parameter count changed")

# Diagnostic IDs only; not approved Day 20 semantic annotations.
reasoning_ids = torch.zeros(
    (1, 5),
    dtype=torch.long,
)

# Controlled feature input, not a processed LIBERO state.
state = torch.linspace(
    -0.3,
    0.3,
    steps=in_features,
    dtype=torch.float32,
).unsqueeze(0)

print("Adapter parameters:", adapter_total)
print("Diagnostic reasoning IDs:", reasoning_ids.tolist())
print("PASS: exactly five categorical inputs")

section("4. VERIFY INITIAL IDENTITY PRESERVATION")

with torch.no_grad():
    baseline = projection(state)
    delta = adapter(reasoning_ids)

require(
    tuple(delta.shape) == (1, out_features),
    "Adapter output shape mismatch",
)

require(
    torch.count_nonzero(delta).item() == 0,
    "Initial adapter output is not zero",
)

print("PASS: adapter delta is exactly zero at initialization")

section("5. CONTROLLED BACKWARD THROUGH REAL PROJECTION HOOK")

adapter.zero_grad(set_to_none=True)

original_hooks = len(projection._forward_hooks)

direction = torch.linspace(
    0.1,
    1.0,
    steps=out_features,
    dtype=torch.float32,
).unsqueeze(0)

with inject_reasoning_at_state_projection(
    projection,
    adapter,
    reasoning_ids,
) as calls:

    hooked_output = projection(state)

    require(
        torch.equal(hooked_output.detach(), baseline),
        "Zero adapter changed pretrained baseline",
    )

    require(
        calls["count"] == 1,
        "Unexpected adapter hook call count",
    )

    # Diagnostic gradient probe only, NOT native policy loss.
    diagnostic_scalar = (hooked_output * direction).sum()

    diagnostic_scalar.backward()

require(
    len(projection._forward_hooks) == original_hooks,
    "Adapter hook was not removed",
)

print("PASS: real projection hook called exactly once")
print("PASS: zero adapter preserved exact baseline")
print("PASS: temporary hook removed")

section("6. VERIFY GRADIENT OWNERSHIP")

final_layer = adapter.projector[-1]

require(
    final_layer.weight.grad is not None,
    "Final adapter projection weight received no gradient",
)

require(
    final_layer.bias.grad is not None,
    "Final adapter projection bias received no gradient",
)

weight_grad_norm = float(
    final_layer.weight.grad.norm().item()
)

bias_grad_norm = float(
    final_layer.bias.grad.norm().item()
)

require(weight_grad_norm > 0, "Zero final-weight gradient")
require(bias_grad_norm > 0, "Zero final-bias gradient")

for name, parameter in adapter.named_parameters():
    if parameter.grad is not None:
        require(
            torch.isfinite(parameter.grad).all().item(),
            "Nonfinite adapter gradient: " + name,
        )

upstream_nonzero = 0

for name, parameter in adapter.named_parameters():
    if name.startswith("projector.3."):
        continue

    if parameter.grad is not None:
        upstream_nonzero += int(
            torch.count_nonzero(parameter.grad).item()
        )

require(
    upstream_nonzero == 0,
    "Unexpected upstream gradient at zero initialization",
)

require(
    all(p.grad is None for p in projection.parameters()),
    "Frozen pretrained projection received parameter gradients",
)

print("PASS: final adapter weight gradient nonzero")
print("PASS: final adapter bias gradient nonzero")
print("PASS: adapter gradients finite")
print("PASS: upstream adapter gradients zero at initialization")
print("PASS: pretrained projection parameter gradients absent")

print("Final weight gradient norm:", weight_grad_norm)
print("Final bias gradient norm:", bias_grad_norm)

section("7. VERIFY PRETRAINED WEIGHT INTEGRITY")

require(
    torch.equal(projection.weight.detach(), weight_before),
    "Pretrained projection weight changed",
)

require(
    torch.equal(projection.bias.detach(), bias_before),
    "Pretrained projection bias changed",
)

with torch.no_grad():
    restored_output = projection(state)

require(
    torch.equal(restored_output, baseline),
    "Projection output changed after hook removal",
)

print("PASS: pretrained projection weight unchanged")
print("PASS: pretrained projection bias unchanged")
print("PASS: baseline restored after adapter hook")

section("8. SAVE DIAGNOSTIC EVIDENCE")

evidence = {
    "day": 23,
    "block": 3,
    "starting_commit": "c7857b1",
    "test": "real_state_projection_gradient_diagnostic",
    "checkpoint_weight_key": weight_key,
    "state_projection_shape": list(weight.shape),
    "adapter_parameters": adapter_total,
    "semantic_field_count": 5,
    "diagnostic_ids_only": True,
    "native_action_loss_used": False,
    "native_action_gradient_verified": False,
    "exact_baseline_preserved": True,
    "final_weight_gradient_norm": weight_grad_norm,
    "final_bias_gradient_norm": bias_grad_norm,
    "upstream_nonzero_gradient_elements": upstream_nonzero,
    "pretrained_projection_unchanged": True,
    "temporary_hook_removed": True,
    "optimizer_created": False,
    "optimizer_step_executed": False,
    "training_executed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

out = ROOT / (
    "outputs/day23/04_real_projection_gradient_diagnostic.json"
)

out.parent.mkdir(parents=True, exist_ok=True)

out.write_text(
    json.dumps(evidence, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: diagnostic evidence saved")
print("Evidence:", out.relative_to(ROOT))

section("9. RESEARCH STATUS")

print("Real pretrained projection used: YES")
print("Full pretrained model loaded: NO")
print("Genuine native action loss used: NO")
print("Controlled backward pass: YES")
print("Optimizer step: NO")
print("Learned training: NO")
print("G5: UNVERIFIED")
print("Training readiness: FALSE")

section("BLOCK 3 REAL-PROJECTION GRADIENT DIAGNOSTIC COMPLETE")
