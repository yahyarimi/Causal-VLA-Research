"""Day 27 Block 3: real LIBERO tensor continuity and CUDA isolation."""

from pathlib import Path
from dataclasses import replace
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from src.reasoning.libero_tensor_bridge import (
    read_local_policy_tensors,
    tensor_fingerprint,
    verify_local_tensor_continuity,
)
from src.reasoning.temporal_provenance import (
    TemporalProvenanceBoundary,
)
from src.reasoning.temporal_adapter_guard import (
    guarded_temporal_adapter_injection,
)
from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
)


BASELINE = "81ed166"
REPORT = ROOT / "outputs/day27/03_tensor_continuity_gpu.json"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def parameter_fingerprint(module):
    digest = hashlib.sha256()

    for name, value in sorted(module.state_dict().items()):
        value = value.detach().cpu().contiguous()

        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())

    return digest.hexdigest()


section("DAY 27 BLOCK 3 — SOURCE-TO-TENSOR GPU SAFETY")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 baseline"
)

require(
    git("branch", "--show-current") == "main",
    "Unexpected branch"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository not synchronized"
)

expected = {
    "?? src/reasoning/libero_tensor_bridge.py",
    "?? experiments/day27/03_verify_tensor_continuity_gpu.py",
}

require(
    set(git(
        "status", "--porcelain", "--untracked-files=all"
    ).splitlines()) == expected,
    "Unexpected working-tree changes"
)

require(not REPORT.exists(), "Evidence already exists")

print("PASS: Block 2 baseline and artifact scope")


section("1. LOAD ACTUAL LIBERO TRAIN OBSERVATIONS")

accepted = json.loads(
    (
        ROOT /
        "outputs/day20/07_accepted_ground_truth_annotations.json"
    ).read_text(encoding="utf-8")
)

matches = [
    entry
    for entry in accepted["accepted_annotations"]
    if entry["packet_id"] == "task00_demo_0_slot1_t0019"
]

require(len(matches) == 1, "Reference selection mismatch")

annotation = matches[0]

task_file = annotation["task_file"]
episode_id = annotation["episode_id"]
timestep = int(annotation["t"])

bundle = read_local_policy_tensors(
    task_file,
    episode_id,
    timestep,
)

observations = bundle.policy_observations

require(
    set(observations) == {
        "observation.images.image",
        "observation.images.image2",
        "observation.state",
    },
    "Unexpected bridge fields"
)

require(
    all(not value.requires_grad for value in observations.values()),
    "Observation tensors unexpectedly require gradients"
)

require(
    "task" not in observations
    and "action" not in observations,
    "Unverified instruction or expert action entered bridge"
)

audit = verify_local_tensor_continuity(bundle)

require(
    audit["local_read_continuity_verified"] is True,
    "Local read continuity failed"
)

require(
    audit["original_dataset_authenticated"] is False,
    "Original dataset incorrectly authenticated"
)

require(
    audit["reasoning_conditioning_authorized"] is False,
    "Reasoning prematurely authorized"
)

print("PASS: actual LIBERO observations converted")
print("PASS: image shapes [1,3,256,256]")
print("PASS: robot state shape [1,8]")
print("PASS: direct local-source reread matches tensors")
print("PASS: task and action excluded from bridge")


section("2. VERIFY NEGATIVE CONTINUITY TESTS")

negative_tests = 0
negative_names = []


def reject(name, callback, exceptions):
    global negative_tests

    try:
        callback()
    except exceptions:
        negative_tests += 1
        negative_names.append(name)
        print("PASS:", name)
    else:
        raise AssertionError(
            "Invalid observation accepted: " + name
        )


def changed_tensor(key, replacement):
    modified = {
        name: tensor.clone()
        for name, tensor in observations.items()
    }

    modified[key] = replacement

    return replace(
        bundle,
        policy_observations=modified,
    )


def check_modified(key, replacement):
    verify_local_tensor_continuity(
        changed_tensor(key, replacement)
    )


camera = "observation.images.image"
wrist = "observation.images.image2"
state = "observation.state"

reject(
    "modified agent camera",
    lambda: check_modified(
        camera, observations[camera] + 0.01
    ),
    ValueError,
)

reject(
    "modified wrist camera",
    lambda: check_modified(
        wrist, observations[wrist] + 0.01
    ),
    ValueError,
)

reject(
    "modified robot state",
    lambda: check_modified(
        state, observations[state] + 0.5
    ),
    ValueError,
)

reject(
    "missing camera",
    lambda: verify_local_tensor_continuity(
        replace(
            bundle,
            policy_observations={
                k: v for k, v in observations.items()
                if k != camera
            },
        )
    ),
    ValueError,
)

reject(
    "expert action injected",
    lambda: verify_local_tensor_continuity(
        replace(
            bundle,
            policy_observations={
                **observations,
                "action": torch.zeros(1, 50, 7),
            },
        )
    ),
    ValueError,
)

reject(
    "gold reasoning injected",
    lambda: verify_local_tensor_continuity(
        replace(
            bundle,
            policy_observations={
                **observations,
                "gold_reasoning": torch.zeros(1, 5),
            },
        )
    ),
    ValueError,
)

reject(
    "future observation injected",
    lambda: verify_local_tensor_continuity(
        replace(
            bundle,
            policy_observations={
                **observations,
                "next_observation": torch.zeros(1, 8),
            },
        )
    ),
    ValueError,
)

reject(
    "incorrect camera shape",
    lambda: check_modified(
        camera, torch.zeros(1, 3, 128, 128)
    ),
    ValueError,
)

reject(
    "incorrect state dtype",
    lambda: check_modified(
        state, observations[state].double()
    ),
    ValueError,
)

bad_state = observations[state].clone()
bad_state[0, 0] = float("nan")

reject(
    "nonfinite state",
    lambda: check_modified(state, bad_state),
    ValueError,
)

reject(
    "incorrect tensor fingerprint",
    lambda: verify_local_tensor_continuity(
        replace(bundle, tensor_sha256="0" * 64)
    ),
    ValueError,
)

reject(
    "forged receipt episode",
    lambda: verify_local_tensor_continuity(
        replace(
            bundle,
            source_receipt=replace(
                bundle.source_receipt,
                episode_id="demo_99999",
            ),
        )
    ),
    ValueError,
)

reject(
    "forged receipt timestep",
    lambda: verify_local_tensor_continuity(
        replace(
            bundle,
            source_receipt=replace(
                bundle.source_receipt,
                timestep=100000,
            ),
        )
    ),
    IndexError,
)

# Even if a caller computes a matching hash for modified
# tensors, the verifier re-reads the local source.
forged_observations = {
    k: v.clone()
    for k, v in observations.items()
}

forged_observations[camera] = (
    forged_observations[camera] + 0.02
)

forged_bundle = replace(
    bundle,
    policy_observations=forged_observations,
    tensor_sha256=tensor_fingerprint(forged_observations),
)

reject(
    "forged tensors with recomputed matching digest",
    lambda: verify_local_tensor_continuity(forged_bundle),
    ValueError,
)

require(negative_tests == 14, "Negative-test count mismatch")


section("3. SELECT SAFE GPU CONFIGURATION")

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

torch.manual_seed(2703)

projection = torch.nn.Linear(8, 960).to(device)
projection.requires_grad_(False)
projection.eval()

adapter = ReasoningStateAdapter(
    vocab_sizes=(5, 4, 5, 6, 5),
    hidden_size=960,
).to(device)

adapter.requires_grad_(False)
adapter.eval()

projection_hash = parameter_fingerprint(projection)
adapter_hash = parameter_fingerprint(adapter)

with torch.inference_mode():
    output_before = projection(
        observations[state].to(device)
    ).detach().clone()

original_hook_count = len(projection._forward_hooks)

print("PASS: frozen projection and adapter initialized")


section("4. VERIFY TEMPORAL GUARD WITH REAL OBSERVATION TENSORS")

# This string is a diagnostic task input, NOT authenticated
# runtime instruction provenance and NOT gold reasoning.
diagnostic_task = "pick up the black bowl"

batch = {
    **{
        key: value.to(device)
        for key, value in observations.items()
    },
    "task": [diagnostic_task],
}

temporal_boundary = TemporalProvenanceBoundary

stamps = temporal_boundary.make_untrusted_claims(
    batch,
    episode_id=episode_id,
    timestep=timestep,
)

guard_tests = 0


def deny(name, candidate_batch, candidate_stamps):
    global guard_tests

    try:
        with guarded_temporal_adapter_injection(
            projection,
            adapter,
            candidate_batch,
            candidate_stamps,
            claimed_episode_id=episode_id,
            claimed_timestep=timestep,
        ):
            raise AssertionError("Unauthorized guard entered")
    except (PermissionError, ValueError, TypeError):
        pass
    else:
        raise AssertionError("Guard accepted: " + name)

    require(
        len(projection._forward_hooks) == original_hook_count,
        "Unexpected forward hook installed"
    )

    guard_tests += 1
    print("PASS:", name)


deny(
    "real-source observation still not authorized",
    batch,
    stamps,
)

modified_batch = dict(batch)
modified_batch[state] = torch.ones(
    1, 8, device=device
)

deny(
    "modified GPU robot state rejected",
    modified_batch,
    stamps,
)

modified_batch = dict(batch)
modified_batch["gold_reasoning"] = torch.zeros(
    1, 5, device=device
)

deny(
    "gold reasoning cannot enter guarded inference",
    modified_batch,
    stamps,
)

# Caller-generated matching stamps remain insufficient.
forged_stamps = temporal_boundary.make_untrusted_claims(
    batch,
    episode_id=episode_id,
    timestep=timestep,
)

deny(
    "self-attested metadata still cannot authorize adapter",
    batch,
    forged_stamps,
)

require(guard_tests == 4, "Guard test count mismatch")


section("5. VERIFY GPU PARAMETER INTEGRITY")

with torch.inference_mode():
    output_after = projection(
        observations[state].to(device)
    ).detach().clone()

require(
    torch.equal(output_before, output_after),
    "Projection output changed"
)

require(
    parameter_fingerprint(projection) == projection_hash,
    "Projection parameters changed"
)

require(
    parameter_fingerprint(adapter) == adapter_hash,
    "Adapter parameters changed"
)

require(
    len(projection._forward_hooks) == original_hook_count,
    "Unexpected forward hooks"
)

require(
    all(p.grad is None for p in projection.parameters()),
    "Projection gradients unexpectedly populated"
)

require(
    all(p.grad is None for p in adapter.parameters()),
    "Adapter gradients unexpectedly populated"
)

print("PASS: GPU projection output unchanged")
print("PASS: projection and adapter parameters unchanged")
print("PASS: no unexpected hooks or gradients")


section("6. SAVE SCIENTIFIC EVIDENCE")

evidence = {
    "research_day": 27,
    "block": 3,
    "baseline_commit": BASELINE,
    "status": "LOCAL_TENSOR_CONTINUITY_GPU_TESTS_PASSED",
    "input_source": "real_local_libero_hdf5",
    "source_episode": episode_id,
    "source_timestep": timestep,
    "source_observation_sha256":
        bundle.source_receipt.observation_sha256,
    "policy_tensor_sha256": bundle.tensor_sha256,
    "local_source_reread_consistent": True,
    "day23_preprocessing_contract_used": True,
    "bridge_excluded_task_instruction": True,
    "bridge_excluded_expert_actions": True,
    "bridge_excluded_gold_reasoning": True,
    "continuity_negative_tests_passed": negative_tests,
    "continuity_negative_test_names": negative_names,
    "compute_device": device,
    "gpu_details": gpu,
    "guard_negative_tests_passed": guard_tests,
    "guard_denied_all_tested_requests": True,
    "projection_output_unchanged": True,
    "projection_parameters_unchanged": True,
    "adapter_parameters_unchanged": True,
    "unexpected_forward_hooks": 0,
    "parameter_gradients_absent": True,
    "original_dataset_authenticated": False,
    "physical_capture_time_verified": False,
    "runtime_task_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_integration_verified": False,
    "adapter_conditioning_authorized": False,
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
    json.dumps(evidence, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: experimental evidence saved")
print("Continuity negative tests:", negative_tests)
print("Guard negative tests:", guard_tests)
print("Compute device:", device)
print("Full SmolVLA loaded: NO")
print("Training performed: NO")
print("Optimizer steps: ZERO")
print("G5: UNVERIFIED")
print("Block 3: TESTED; GIT CLOSURE PENDING")

section("DAY 27 BLOCK 3 TEST COMPLETE")
