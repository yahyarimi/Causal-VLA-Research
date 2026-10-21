"""Day 24 Block 3: adapter checkpoint and isolation diagnostics.

No full pretrained model, optimizer, training, or policy evaluation.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import subprocess
import sys

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.learned_state_adapter import ReasoningStateAdapter
from src.reasoning.semantic_encoder import FiveFieldSemanticEncoder


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def load_json(relative):
    return json.loads((ROOT / relative).read_text())


def fingerprint(state):
    h = hashlib.sha256()

    for name, tensor in sorted(state.items()):
        cpu = tensor.detach().cpu().contiguous()

        h.update(name.encode())
        h.update(str(cpu.dtype).encode())
        h.update(str(tuple(cpu.shape)).encode())
        h.update(cpu.numpy().tobytes())

    return h.hexdigest()


def snapshot(model):
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def same_state(first, second):
    return (
        first.keys() == second.keys()
        and all(
            torch.equal(first[name], second[name])
            for name in first
        )
    )


def make_adapter(vocab_sizes, device):
    model = ReasoningStateAdapter(
        vocab_sizes=tuple(vocab_sizes),
        hidden_size=960,
    )
    return model.to(device)


def heading(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


heading("DAY 24 BLOCK 3 — CHECKPOINT AND ISOLATION TESTS")

require(
    git("rev-parse", "--short", "HEAD") == "a104e13",
    "Unexpected Block 2 baseline"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Local and remote-tracking branches differ"
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch"
)

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all"
        ).splitlines()
    ) == {
        "?? experiments/day24/"
        "03_verify_adapter_checkpoint_isolation.py"
    },
    "Unexpected working-tree changes"
)

print("PASS: Block 2 Git baseline verified")


heading("1. LOAD VERIFIED ENCODER EVIDENCE")

evidence = load_json(
    "outputs/day24/02_five_field_encoder_verification.json"
)

require(
    evidence["g5_status"] == "UNVERIFIED",
    "Unexpected G5 status"
)

require(
    evidence["training_performed"] is False,
    "Previous evidence reports training"
)

encoder = FiveFieldSemanticEncoder(
    evidence["vocabularies"]
)

require(
    encoder.vocab_sizes == (5, 4, 5, 6, 5),
    "Incorrect adapter vocabulary sizes"
)

train_records = [
    record for record in evidence["records"]
    if record["split"] == "train"
]

require(
    len(train_records) == 8,
    "Incorrect TRAIN reference count"
)

require(
    all(not record["component_masks"]["u_gripper"]
        for record in train_records),
    "Gripper mask violation"
)

print("PASS: five-field encoding evidence verified")
print("PASS: eight TRAIN diagnostic records identified")
print("PASS: uncertain gripper labels remain masked")


heading("2. SELECT SAFE COMPUTE DEVICE")

device = "cpu"
gpu = {
    "cuda_available": torch.cuda.is_available()
}

if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()

    gpu["total_mib"] = round(total / 1048576)
    gpu["free_mib"] = round(free / 1048576)
    gpu["name"] = torch.cuda.get_device_name(0)

    if free >= 256 * 1048576:
        device = "cuda"

torch.manual_seed(2403)

print("Device:", device)
print("GPU:", gpu)


heading("3. ZERO-INITIALIZATION CHECKPOINT ROUND-TRIP")

adapter = make_adapter(encoder.vocab_sizes, device)
adapter.eval()

ids = torch.tensor(
    [train_records[0]["reasoning_ids"]],
    dtype=torch.long,
    device=device,
)

original_state = snapshot(adapter)
original_hash = fingerprint(original_state)

with torch.inference_mode():
    original_output = adapter(ids).detach().cpu()

require(
    torch.count_nonzero(original_output).item() == 0,
    "Zero-initialization identity failed"
)

with TemporaryDirectory(prefix="day24_adapter_") as directory:
    directory = Path(directory)

    checkpoint = directory / "adapter_initial.safetensors"

    save_file(
        {
            name: tensor.contiguous()
            for name, tensor in original_state.items()
        },
        str(checkpoint),
    )

    checkpoint_hash = hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()

    reloaded = make_adapter(encoder.vocab_sizes, device)

    reloaded.load_state_dict(
        load_file(str(checkpoint), device="cpu"),
        strict=True,
    )

    require(
        same_state(original_state, snapshot(reloaded)),
        "Exact state-dictionary round-trip failed"
    )

    with torch.inference_mode():
        reloaded_output = reloaded(ids).detach().cpu()

    require(
        torch.equal(original_output, reloaded_output),
        "Output changed during checkpoint round-trip"
    )

    print("PASS: safetensors checkpoint saved and reloaded")
    print("PASS: all parameter tensors exactly identical")
    print("PASS: zero-initialization output exactly preserved")


    heading("4. NONZERO SYNTHETIC CHECKPOINT ROUND-TRIP")

    # Deliberately perturb a parameter to test serialization.
    # This is NOT learning and involves NO optimizer step.
    with torch.no_grad():
        adapter.projector[-1].bias[0] = 0.125

    perturbed_state = snapshot(adapter)
    perturbed_hash = fingerprint(perturbed_state)

    require(
        perturbed_hash != original_hash,
        "Synthetic perturbation was not detected"
    )

    with torch.inference_mode():
        perturbed_output = adapter(ids).detach().cpu()

    require(
        torch.count_nonzero(perturbed_output).item() > 0,
        "Synthetic nonzero output missing"
    )

    perturbed_checkpoint = (
        directory / "adapter_synthetic_perturbation.safetensors"
    )

    save_file(
        {
            name: tensor.contiguous()
            for name, tensor in perturbed_state.items()
        },
        str(perturbed_checkpoint),
    )

    restored = make_adapter(encoder.vocab_sizes, device)

    restored.load_state_dict(
        load_file(
            str(perturbed_checkpoint),
            device="cpu",
        ),
        strict=True,
    )

    with torch.inference_mode():
        restored_output = restored(ids).detach().cpu()

    require(
        same_state(perturbed_state, snapshot(restored)),
        "Perturbed state round-trip failed"
    )

    require(
        torch.equal(perturbed_output, restored_output),
        "Perturbed output round-trip failed"
    )

    print("PASS: synthetic nonzero parameter preserved")
    print("PASS: synthetic nonzero output preserved")
    print("PASS: no learned checkpoint claim")


    heading("5. NEGATIVE CHECKPOINT TESTS")

    negative_tests = 0

    # Deliberately remove a parameter from a checkpoint.
    incomplete = {
        name: tensor
        for name, tensor in original_state.items()
    }

    removed_name = next(iter(incomplete))
    del incomplete[removed_name]

    try:
        make_adapter(
            encoder.vocab_sizes, "cpu"
        ).load_state_dict(incomplete, strict=True)
    except RuntimeError:
        negative_tests += 1

    # Verify wrong vocabulary dimensions are rejected.
    try:
        incorrect = make_adapter(
            (6, 4, 5, 6, 5), "cpu"
        )

        incorrect.load_state_dict(
            original_state,
            strict=True,
        )

    except RuntimeError:
        negative_tests += 1

    # Verify modified checkpoint bytes fail integrity validation.
    tampered = bytearray(checkpoint.read_bytes())
    tampered[-1] ^= 1

    require(
        hashlib.sha256(tampered).hexdigest()
        != checkpoint_hash,
        "Tampered checkpoint not detected"
    )

    negative_tests += 1

    require(
        negative_tests == 3,
        "Checkpoint negative tests incomplete"
    )

    print("PASS: missing parameter rejected")
    print("PASS: incompatible parameter shape rejected")
    print("PASS: checkpoint tampering detected")


heading("6. FROZEN PARAMETER ISOLATION")

# Small frozen projection surrogate only.
# This is NOT the full pretrained SmolVLA model.
surrogate = torch.nn.Linear(32, 960).to(device)
surrogate.requires_grad_(False)

# Use a fresh zero-initialized adapter.
gradient_adapter = make_adapter(
    encoder.vocab_sizes, device
)

surrogate_before = snapshot(surrogate)
adapter_before = snapshot(gradient_adapter)

features = torch.randn(1, 32, device=device)
target = torch.ones(1, 960, device=device)

output = surrogate(features) + gradient_adapter(ids)

# Synthetic gradient diagnostic, NOT native action loss.
loss = torch.nn.functional.mse_loss(output, target)
loss.backward()

require(
    all(
        parameter.grad is None
        for parameter in surrogate.parameters()
    ),
    "Frozen surrogate received gradients"
)

weight_gradient = (
    gradient_adapter.projector[-1].weight.grad
)
bias_gradient = (
    gradient_adapter.projector[-1].bias.grad
)

require(
    weight_gradient is not None
    and torch.linalg.vector_norm(weight_gradient).item() > 0,
    "Adapter weight gradient missing"
)

require(
    bias_gradient is not None
    and torch.linalg.vector_norm(bias_gradient).item() > 0,
    "Adapter bias gradient missing"
)

require(
    same_state(surrogate_before, snapshot(surrogate)),
    "Frozen surrogate parameters changed"
)

require(
    same_state(adapter_before, snapshot(gradient_adapter)),
    "Adapter parameters changed without optimizer"
)

print("PASS: frozen surrogate gradients absent")
print("PASS: adapter synthetic gradients present")
print("PASS: frozen and adapter parameters unchanged")
print("PASS: zero optimizer steps")

# A real native-loss adapter gradient was independently
# verified in Day 23 Block 3; this does not rerun it.


heading("7. SAVE REPRODUCIBLE EVIDENCE")

report = {
    "day": 24,
    "block": 3,
    "baseline_commit": "a104e13",
    "status": "CHECKPOINT_AND_ISOLATION_DIAGNOSTICS_PASSED",
    "adapter_vocab_sizes": list(encoder.vocab_sizes),
    "compute_device": device,
    "gpu_details": gpu,
    "initial_parameter_fingerprint": original_hash,
    "initial_checkpoint_sha256": checkpoint_hash,
    "synthetic_perturbation_fingerprint": perturbed_hash,
    "initial_checkpoint_roundtrip_verified": True,
    "synthetic_checkpoint_roundtrip_verified": True,
    "checkpoint_negative_tests_passed": negative_tests,
    "frozen_surrogate_gradient_absent": True,
    "adapter_synthetic_gradient_verified": True,
    "surrogate_parameter_integrity_verified": True,
    "adapter_parameter_integrity_without_step": True,
    "full_pretrained_model_loaded": False,
    "learned_checkpoint_verified": False,
    "approved_non_oracle_inference_source": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

output_path = ROOT / (
    "outputs/day24/03_adapter_checkpoint_isolation.json"
)

require(
    not output_path.exists(),
    "Block 3 evidence already exists"
)

output_path.write_text(
    json.dumps(report, indent=2) + "\n"
)

print("PASS: Block 3 evidence JSON saved")
print("Temporary checkpoints: automatically cleaned up")
print("Actual learned checkpoint: NOT VERIFIED")
print("G5: UNVERIFIED")
print("Training readiness: FALSE")
print("Block 3: TESTED; GIT CLOSURE PENDING")
