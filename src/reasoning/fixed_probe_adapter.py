"""
Deterministic nonzero reasoning-adapter probe.

For technical pathway testing only; these weights are not learned
from demonstrations and do not represent semantic reasoning quality.
"""

import hashlib

import torch

from src.reasoning.learned_state_adapter import ReasoningStateAdapter


INITIALIZATION_SEED = 20260929
PROJECTION_SEED = 20260930
PROJECTION_WEIGHT_STD = 0.01

VOCAB_SIZES = (2, 3, 2, 3, 2)
EMBEDDING_DIM = 16

FACTUAL_PROBE_IDS = (0, 0, 0, 0, 0)
ENTITY_EDIT_PROBE_IDS = (0, 1, 0, 0, 0)


def make_fixed_probe_adapter(hidden_size=960):
    """Construct the same untrained nonzero probe on every invocation."""

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(INITIALIZATION_SEED)

        adapter = ReasoningStateAdapter(
            vocab_sizes=VOCAB_SIZES,
            hidden_size=hidden_size,
            embedding_dim=EMBEDDING_DIM,
        )

    final_layer = adapter.projector[-1]

    assert torch.count_nonzero(final_layer.weight).item() == 0
    assert torch.count_nonzero(final_layer.bias).item() == 0

    generator = torch.Generator(device="cpu")
    generator.manual_seed(PROJECTION_SEED)

    with torch.no_grad():
        values = torch.randn(
            final_layer.weight.shape,
            generator=generator,
            dtype=final_layer.weight.dtype,
            device="cpu",
        )

        final_layer.weight.copy_(
            values * PROJECTION_WEIGHT_STD
        )

        final_layer.bias.zero_()

    assert torch.count_nonzero(final_layer.weight).item() > 0
    assert torch.count_nonzero(final_layer.bias).item() == 0

    return adapter.cpu().eval()


def adapter_parameter_sha256(adapter):
    digest = hashlib.sha256()

    for name, parameter in adapter.named_parameters():
        tensor = parameter.detach().cpu().contiguous()

        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()
