"""Day 26 Block 3: GPU temporal-guard and isolation diagnostics."""

from pathlib import Path
from dataclasses import replace
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from src.reasoning.learned_state_adapter import ReasoningStateAdapter
from src.reasoning.temporal_provenance import TemporalProvenanceBoundary
from src.reasoning.temporal_adapter_guard import (
    guarded_temporal_adapter_injection,
)


BASELINE = "290a250"
REPORT = ROOT / "outputs/day26/03_gpu_temporal_guard.json"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def section(title):
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)


def fingerprint(module):
    h = hashlib.sha256()

    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes())

    return h.hexdigest()


section("DAY 26 BLOCK 3 — GPU TEMPORAL SAFETY")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 commit"
)
require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository not synchronized"
)
require(
    git("branch", "--show-current") == "main",
    "Unexpected branch"
)

expected = {
    "?? src/reasoning/temporal_adapter_guard.py",
    "?? experiments/day26/03_verify_gpu_temporal_guard.py",
}

require(
    set(git(
        "status", "--porcelain", "--untracked-files=all"
    ).splitlines()) == expected,
    "Unexpected working-tree changes"
)

require(not REPORT.exists(), "Evidence already exists")

print("PASS: Block 2 baseline verified")


section("1. SELECT SAFE COMPUTE DEVICE")

device = "cpu"
gpu = {"cuda_available": torch.cuda.is_available()}

if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()

    gpu.update({
        "name": torch.cuda.get_device_name(0),
        "total_mib": round(total / 1048576),
        "free_mib": round(free / 1048576),
    })

    if free >= 256 * 1048576:
        device = "cuda"

print("Device:", device)
print("GPU:", gpu)

torch.manual_seed(2603)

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
        torch.zeros(1, 3, 32, 32, device=device),
    "observation.images.image2":
        torch.ones(1, 3, 32, 32, device=device),
    "observation.state":
        torch.zeros(1, 8, device=device),
    "task": ["pick up the black bowl"],
}

episode = "diagnostic_episode_0"
timestep = 19

boundary = TemporalProvenanceBoundary

stamps = boundary.make_untrusted_claims(
    batch,
    episode_id=episode,
    timestep=timestep,
)

projection_hash_before = fingerprint(projection)
adapter_hash_before = fingerprint(adapter)

with torch.inference_mode():
    output_before = projection(
        batch["observation.state"]
    ).detach().clone()

hook_count_before = len(projection._forward_hooks)

print("PASS: frozen projection and adapter initialized")


section("2. TEST GUARDED TEMPORAL REJECTION")

negative_tests = 0
test_names = []


def reject(
    name,
    candidate_batch=None,
    candidate_stamps=None,
    *,
    episode_id=episode,
    t=timestep,
    reasoning_ids=None,
):
    global negative_tests

    if candidate_batch is None:
        candidate_batch = batch

    if candidate_stamps is None:
        candidate_stamps = stamps

    try:
        with guarded_temporal_adapter_injection(
            projection,
            adapter,
            candidate_batch,
            candidate_stamps,
            claimed_episode_id=episode_id,
            claimed_timestep=t,
            reasoning_ids=reasoning_ids,
        ):
            raise AssertionError(
                "Unauthorized guard context entered"
            )
    except (PermissionError, ValueError, TypeError):
        pass
    else:
        raise AssertionError(
            "Unauthorized conditioning accepted: " + name
        )

    require(
        len(projection._forward_hooks) == hook_count_before,
        "Rejected request installed a hook"
    )

    negative_tests += 1
    test_names.append(name)
    print("PASS:", name)


def changed_stamp(stamp_role, **updates):
    copy = dict(stamps)
    copy[stamp_role] = replace(
        copy[stamp_role], **updates
    )
    return copy


camera = "observation.images.image"

reject("valid self-attested metadata still denied")

reject(
    "externally supplied reasoning IDs denied",
    reasoning_ids=torch.zeros(
        1, 5, dtype=torch.long, device=device
    ),
)

reject(
    "future camera frame claim",
    candidate_stamps=changed_stamp(
        camera, timestep=timestep + 1
    ),
)

reject(
    "stale camera frame claim",
    candidate_stamps=changed_stamp(
        camera, timestep=timestep - 1
    ),
)

reject(
    "cross-episode frame claim",
    candidate_stamps=changed_stamp(
        camera, episode_id="different_episode"
    ),
)

reject(
    "incorrect frame role",
    candidate_stamps=changed_stamp(
        camera, role="expert_action"
    ),
)

changed = dict(batch)
changed[camera] = torch.full(
    (1, 3, 32, 32), 0.75, device=device
)

reject(
    "modified image payload",
    candidate_batch=changed,
)

changed = dict(batch)
changed["observation.state"] = torch.ones(
    1, 8, device=device
)

reject(
    "modified robot state",
    candidate_batch=changed,
)

changed = dict(batch)
changed["task"] = ["move to a different object"]

reject(
    "modified task instruction",
    candidate_batch=changed,
)

changed = dict(batch)
changed["expert_action"] = torch.zeros(
    1, 7, device=device
)

reject(
    "expert action injected",
    candidate_batch=changed,
)

changed = dict(batch)
changed["gold_reasoning"] = ["approach_object"]

reject(
    "gold reasoning injected",
    candidate_batch=changed,
)

missing = dict(stamps)
del missing["task"]

reject(
    "missing task metadata",
    candidate_stamps=missing,
)

reject(
    "claimed future query timestep",
    t=timestep + 1,
)

# Even when the caller regenerates matching metadata
# for a forged image, conditioning MUST remain denied.
forged_batch = dict(batch)
forged_batch[camera] = torch.full(
    (1, 3, 32, 32), 0.5, device=device
)

forged_stamps = boundary.make_untrusted_claims(
    forged_batch,
    episode_id=episode,
    timestep=timestep,
)

forged_consistency = boundary.audit_declared_alignment(
    forged_batch,
    forged_stamps,
    claimed_episode_id=episode,
    claimed_timestep=timestep,
)

require(
    forged_consistency.declared_alignment_consistent is True,
    "Forged self-attested consistency test failed"
)

require(
    forged_consistency.sensor_origin_authenticated is False,
    "Forged payload incorrectly authenticated"
)

reject(
    "self-consistent forged payload still denied",
    candidate_batch=forged_batch,
    candidate_stamps=forged_stamps,
)

require(negative_tests == 14, "Incorrect negative-test count")


section("3. VERIFY MODEL ISOLATION")

with torch.inference_mode():
    output_after = projection(
        batch["observation.state"]
    ).detach().clone()

require(
    torch.equal(output_before, output_after),
    "Projection output changed"
)

require(
    fingerprint(projection) == projection_hash_before,
    "Projection parameters changed"
)

require(
    fingerprint(adapter) == adapter_hash_before,
    "Adapter parameters changed"
)

require(
    len(projection._forward_hooks) == hook_count_before,
    "Unexpected forward hook remains"
)

require(
    all(p.grad is None for p in projection.parameters()),
    "Projection received unexpected gradients"
)

require(
    all(p.grad is None for p in adapter.parameters()),
    "Adapter received unexpected gradients"
)

print("PASS: projection output exactly unchanged")
print("PASS: projection and adapter parameters unchanged")
print("PASS: no unexpected hooks")
print("PASS: no gradients")


section("4. RECORD RESEARCH LIMITATIONS")

print("Self-attested alignment: TESTED")
print("Forged payload consistency: DEMONSTRATED")
print("Authenticated sensor source: UNVERIFIED")
print("Actual timestep authenticity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Adapter conditioning: DENIED")

print("Full pretrained SmolVLA loaded: NO")
print("Optimizer steps: ZERO")
print("Training: NO")


section("5. SAVE EXPERIMENT EVIDENCE")

report = {
    "research_day": 26,
    "block": 3,
    "baseline_commit": BASELINE,
    "status": "GPU_TEMPORAL_GUARD_TESTS_PASSED",
    "compute_device": device,
    "gpu_details": gpu,
    "negative_tests_passed": negative_tests,
    "negative_test_names": test_names,
    "guarded_interface_denied_all_requests": True,
    "forged_metadata_consistency_demonstrated": True,
    "forged_metadata_did_not_authorize_conditioning": True,
    "projection_output_unchanged": True,
    "projection_parameters_unchanged": True,
    "adapter_parameters_unchanged": True,
    "unexpected_forward_hooks": 0,
    "parameter_gradients_absent": True,
    "actual_sensor_origin_authenticated": False,
    "actual_timestep_verified": False,
    "non_oracle_generator_verified": False,
    "adapter_conditioning_authorized": False,
    "global_prototype_hook_disabled": False,
    "full_smolvla_loaded": False,
    "native_action_loss_used": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "training_readiness": False,
}

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: experiment evidence saved")
print("Negative tests:", negative_tests)
print("Compute device:", device)
print("G5: UNVERIFIED")
print("Training readiness: FALSE")
print("Block 3: TESTED; GIT CLOSURE PENDING")

section("DAY 26 BLOCK 3 TEST COMPLETE")
