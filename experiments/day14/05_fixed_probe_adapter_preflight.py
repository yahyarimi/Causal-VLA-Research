"""
September 29 — Block 3 deterministic nonzero-adapter preflight.

CPU-only adapter computation. No pretrained model loading,
model inference, training, or simulator execution.
"""

import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.fixed_probe_adapter import (
    INITIALIZATION_SEED,
    PROJECTION_SEED,
    PROJECTION_WEIGHT_STD,
    VOCAB_SIZES,
    FACTUAL_PROBE_IDS,
    ENTITY_EDIT_PROBE_IDS,
    adapter_parameter_sha256,
    make_fixed_probe_adapter,
)

OUT = ROOT / "outputs/day14"
OUT.mkdir(parents=True, exist_ok=True)

DESTINATION = OUT / "05_fixed_probe_adapter_preflight.json"

if DESTINATION.exists():
    raise FileExistsError(
        "Existing preflight report will not be overwritten."
    )

torch.set_num_threads(4)

assert sum(
    a != b
    for a, b in zip(
        FACTUAL_PROBE_IDS,
        ENTITY_EDIT_PROBE_IDS,
        strict=True,
    )
) == 1

assert FACTUAL_PROBE_IDS[1] != ENTITY_EDIT_PROBE_IDS[1]

ids_a = torch.tensor(
    [FACTUAL_PROBE_IDS],
    dtype=torch.long,
)

ids_b = torch.tensor(
    [ENTITY_EDIT_PROBE_IDS],
    dtype=torch.long,
)

adapter = make_fixed_probe_adapter(hidden_size=960)

with torch.no_grad():
    delta_a = adapter(ids_a)
    delta_b = adapter(ids_b)
    repeated_a = adapter(ids_a)

assert delta_a.shape == (1, 960)
assert delta_b.shape == (1, 960)

assert torch.isfinite(delta_a).all().item()
assert torch.isfinite(delta_b).all().item()

assert torch.count_nonzero(delta_a).item() > 0
assert torch.count_nonzero(delta_b).item() > 0

assert torch.equal(delta_a, repeated_a)
assert not torch.equal(delta_a, delta_b)

delta_a_l2 = float(torch.linalg.vector_norm(delta_a).item())

delta_difference_l2 = float(
    torch.linalg.vector_norm(delta_a - delta_b).item()
)

assert delta_a_l2 > 0
assert delta_difference_l2 > 0

parameter_hash = adapter_parameter_sha256(adapter)

# Deliberately disturb the ambient RNG. Construction must remain
# identical because the probe uses its own fixed initialization.
torch.manual_seed(12345)
_ = torch.randn(100)

independent_adapter = make_fixed_probe_adapter(hidden_size=960)

assert (
    adapter_parameter_sha256(independent_adapter)
    == parameter_hash
)

with torch.no_grad():
    independent_a = independent_adapter(ids_a)
    independent_b = independent_adapter(ids_b)

assert torch.equal(independent_a, delta_a)
assert torch.equal(independent_b, delta_b)


def tensor_hash(tensor):
    value = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(value.tobytes()).hexdigest()


report = {
    "schema_version": "day14_fixed_probe_preflight_v1",
    "date": "2026-09-29",
    "block": 3,
    "scope": "untrained_synthetic_categorical_conditioning_probe",
    "checkpoint_loaded": False,
    "model_inferences": 0,
    "adapter_training_steps": 0,
    "simulator_actions": 0,
    "hidden_size": 960,
    "vocab_sizes": list(VOCAB_SIZES),
    "initialization_seed": INITIALIZATION_SEED,
    "projection_seed": PROJECTION_SEED,
    "projection_weight_std": PROJECTION_WEIGHT_STD,
    "projection_bias_zero": True,
    "reasoning_ids_a": list(FACTUAL_PROBE_IDS),
    "reasoning_ids_b": list(ENTITY_EDIT_PROBE_IDS),
    "changed_field": "e_t",
    "independent_semantic_validity_established": False,
    "adapter_parameter_sha256": parameter_hash,
    "delta_a_sha256": tensor_hash(delta_a),
    "delta_b_sha256": tensor_hash(delta_b),
    "delta_a_l2": delta_a_l2,
    "delta_difference_l2": delta_difference_l2,
    "exact_repeat_verified": True,
    "independent_construction_verified": True,
}

temporary = DESTINATION.with_suffix(".json.tmp")

temporary.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

temporary.replace(DESTINATION)

print("=" * 72)
print("SEPTEMBER 29 — FIXED NONZERO ADAPTER PREFLIGHT")
print("=" * 72)

print("Adapter parameters SHA-256:", parameter_hash)
print("Reasoning IDs A:", list(FACTUAL_PROBE_IDS))
print("Reasoning IDs B:", list(ENTITY_EDIT_PROBE_IDS))
print("Changed categorical field: e_t")
print("Adapter output A L2:", delta_a_l2)
print("Adapter output A/B difference L2:", delta_difference_l2)

print()
print("PASS: nonzero adapter output")
print("PASS: single-field categorical intervention")
print("PASS: different reasoning IDs produce different adapter vectors")
print("PASS: repeated outputs are exactly equal")
print("PASS: independently reconstructed weights and outputs are equal")
print("PASS: no checkpoint loaded or model training performed")
print("FIXED PROBE ADAPTER PREFLIGHT: PASS")
