"""Day 25 Block 3: GPU guard and isolation diagnostics."""

from pathlib import Path
import sys
import json
import hashlib
import subprocess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
)
from src.reasoning.inference_adapter_guard import (
    guarded_inference_adapter_injection,
)


def require(value, message):
    if not value:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def fingerprint(module):
    digest = hashlib.sha256()

    for name, tensor in sorted(module.state_dict().items()):
        data = tensor.detach().cpu().contiguous()

        digest.update(name.encode())
        digest.update(str(data.dtype).encode())
        digest.update(str(tuple(data.shape)).encode())
        digest.update(data.numpy().tobytes())

    return digest.hexdigest()


heading("DAY 25 BLOCK 3 — GPU ADAPTER SAFETY")

require(
    git("rev-parse", "--short", "HEAD") == "803629a",
    "Unexpected Block 2 baseline"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization mismatch"
)

require(
    git("branch", "--show-current") == "main",
    "Unexpected branch"
)

expected = {
    "?? src/reasoning/inference_adapter_guard.py",
    "?? experiments/day25/03_verify_gpu_adapter_guard.py",
}

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all"
        ).splitlines()
    ) == expected,
    "Unexpected working-tree changes"
)

print("PASS: Git baseline and artifact scope")


heading("1. GPU AND MODEL CONFIGURATION")

device = "cpu"
gpu_info = {"cuda_available": torch.cuda.is_available()}

if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()

    gpu_info.update({
        "name": torch.cuda.get_device_name(0),
        "total_mib": round(total / 1048576),
        "free_mib": round(free / 1048576),
    })

    if free >= 256 * 1048576:
        device = "cuda"

print("Device:", device)
print("GPU:", gpu_info)

torch.manual_seed(2503)

projection = torch.nn.Linear(8, 960).to(device)
projection.requires_grad_(False)

adapter = ReasoningStateAdapter(
    vocab_sizes=(5, 4, 5, 6, 5),
    hidden_size=960,
).to(device)

adapter.requires_grad_(False)
projection.eval()
adapter.eval()

batch = {
    "observation.images.image":
        torch.zeros(1, 3, 64, 64, device=device),
    "observation.images.image2":
        torch.zeros(1, 3, 64, 64, device=device),
    "observation.state":
        torch.zeros(1, 8, device=device),
    "task": ["pick up the black bowl"],
}

projection_before = fingerprint(projection)
adapter_before = fingerprint(adapter)

with torch.inference_mode():
    output_before = projection(batch["observation.state"]).clone()

initial_hook_count = len(projection._forward_hooks)

print("PASS: small frozen projection and adapter initialized")


heading("2. VERIFY DENY-BY-DEFAULT INTEGRATION")

rejections = 0

def rejected(name, test_batch, reasoning_ids=None):
    global rejections

    try:
        with guarded_inference_adapter_injection(
            projection,
            adapter,
            test_batch,
            reasoning_ids=reasoning_ids,
        ):
            raise AssertionError("Unauthorized guard entry")
    except (PermissionError, ValueError, TypeError):
        rejections += 1
    else:
        raise AssertionError("Unsafe conditioning authorized")

    require(
        len(projection._forward_hooks) == initial_hook_count,
        "Rejected request installed a forward hook"
    )

    print("PASS:", name)


rejected("no reasoning generator", batch)

rejected(
    "external categorical IDs",
    batch,
    torch.zeros(1, 5, dtype=torch.long, device=device),
)

for name, key in [
    ("gold reasoning", "reasoning"),
    ("future observation", "next_observation"),
    ("expert action", "expert_action"),
    ("held-out label", "validation_label"),
]:
    modified = dict(batch)
    modified[key] = "unauthorized"

    rejected(name, modified)

modified = dict(batch)
modified["task"] = [""]

rejected("empty task", modified)

modified = dict(batch)
modified["observation.state"] = torch.full(
    (1, 8),
    float("nan"),
    device=device,
)

rejected("nonfinite state", modified)

require(rejections == 8, "Negative tests incomplete")


heading("3. VERIFY OUTPUT AND PARAMETER INTEGRITY")

with torch.inference_mode():
    output_after = projection(batch["observation.state"])

require(
    torch.equal(output_before, output_after),
    "Projection output changed after rejected requests"
)

require(
    fingerprint(projection) == projection_before,
    "Frozen projection parameters changed"
)

require(
    fingerprint(adapter) == adapter_before,
    "Adapter parameters changed"
)

require(
    all(p.grad is None for p in projection.parameters()),
    "Frozen projection received gradients"
)

require(
    all(p.grad is None for p in adapter.parameters()),
    "Adapter received gradients"
)

require(
    len(projection._forward_hooks) == initial_hook_count,
    "Unexpected forward hook remained"
)

print("PASS: projection output unchanged")
print("PASS: all tested parameters unchanged")
print("PASS: gradients absent")
print("PASS: no adapter hook installed")


heading("4. SAVE EXPERIMENT EVIDENCE")

report = {
    "research_day": 25,
    "block": 3,
    "baseline_commit": "803629a",
    "status": "GPU_GUARD_DIAGNOSTICS_PASSED",
    "compute_device": device,
    "gpu_details": gpu_info,
    "negative_tests_passed": rejections,
    "guarded_interface_denied_all_requests": True,
    "projection_output_unchanged": True,
    "projection_parameters_unchanged": True,
    "adapter_parameters_unchanged": True,
    "unexpected_forward_hooks": 0,
    "gradients_absent": True,
    "direct_prototype_hook_globally_disabled": False,
    "validated_non_oracle_generator": False,
    "adapter_conditioning_authorized": False,
    "real_smolvla_loaded": False,
    "native_action_loss_used": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

path = ROOT / "outputs/day25/03_gpu_adapter_guard.json"

require(not path.exists(), "Evidence file already exists")

path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: experimental evidence saved")
print("Negative tests:", rejections)
print("Training: NO")
print("Optimizer steps: ZERO")
print("G5: UNVERIFIED")
print("Block 3: TESTED; GIT CLOSURE PENDING")

heading("DAY 25 BLOCK 3 TEST COMPLETE")
