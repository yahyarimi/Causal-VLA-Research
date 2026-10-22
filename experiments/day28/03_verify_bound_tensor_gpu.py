"""Day 28 Block 3: descriptor-bound continuity and GPU isolation."""

from pathlib import Path
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from src.reasoning.bound_tensor_continuity import (
    read_bound_policy_observations,
    verify_bound_tensor_continuity,
)
from src.reasoning.libero_tensor_bridge import tensor_fingerprint
from src.reasoning.learned_state_adapter import ReasoningStateAdapter
from src.reasoning.temporal_provenance import TemporalProvenanceBoundary
from src.reasoning.temporal_adapter_guard import (
    guarded_temporal_adapter_injection,
)


BASELINE = "fb4621e"

REPORT = ROOT / "outputs/day28/03_bound_tensor_gpu.json"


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

    for name, parameter in sorted(module.state_dict().items()):
        value = parameter.detach().cpu().contiguous()

        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())

    return digest.hexdigest()


section("DAY 28 BLOCK 3 — BOUND-SOURCE GPU SAFETY")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 baseline"
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization mismatch"
)

expected = {
    "?? src/reasoning/bound_tensor_continuity.py",
    "?? experiments/day28/03_verify_bound_tensor_gpu.py",
}

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    ) == expected,
    "Unexpected working-tree changes"
)

require(not REPORT.exists(), "Evidence already exists")

print("PASS: Block 2 baseline and artifact scope")


section("1. VERIFY REAL DATASET SOURCE")

previous = json.loads(
    (
        ROOT /
        "outputs/day28/02_bound_hdf5_source_verification.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"] == "BOUND_HDF5_SOURCE_TESTS_PASSED",
    "Block 2 reader evidence not verified"
)

task_file = previous["task_file"]
episode_id = previous["episode_id"]
timestep = previous["timestep"]

bundle = read_bound_policy_observations(
    task_file,
    episode_id,
    timestep,
)

observations = bundle.observations

require(
    set(observations) == {
        "observation.images.image",
        "observation.images.image2",
        "observation.state",
    },
    "Unexpected policy observation fields"
)

require(
    observations["observation.images.image"].shape ==
    (1, 3, 256, 256),
    "Agent image shape mismatch"
)

require(
    observations["observation.images.image2"].shape ==
    (1, 3, 256, 256),
    "Wrist image shape mismatch"
)

require(
    observations["observation.state"].shape == (1, 8),
    "Robot state shape mismatch"
)

require(
    all(
        not value.requires_grad
        for value in observations.values()
    ),
    "Observation tensors unexpectedly require gradients"
)

print("PASS: actual bound-source observations converted")
print("PASS: two cameras [1,3,256,256]")
print("PASS: robot state [1,8]")
print("PASS: task, action and gold labels excluded")


section("2. VERIFY DESCRIPTOR-BOUND TENSOR CONTINUITY")

audit = verify_bound_tensor_continuity(bundle)

require(
    audit["descriptor_bound_reread_consistent"] is True,
    "Descriptor-bound reread failed"
)

require(
    audit["tensor_preprocessing_consistent"] is True,
    "Preprocessing continuity failed"
)

require(
    audit["metadata_fingerprint_consistent"] is True,
    "Metadata fingerprint consistency failed"
)

require(
    bundle.source_receipt.observation_sha256 ==
    previous["observation_sha256"],
    "Block 2 and Block 3 source hashes differ"
)

for field in (
    "original_dataset_authenticated",
    "physical_capture_time_verified",
    "runtime_instruction_authenticated",
    "non_oracle_generator_verified",
    "adapter_conditioning_authorized",
):
    require(
        audit[field] is False,
        "Unsupported provenance assertion: " + field
    )

print("PASS: opened-source receipt consistent")
print("PASS: local observations and tensors consistent")
print("PASS: local metadata fingerprint consistent")
print("PASS: dataset authenticity remains UNVERIFIED")


section("3. VERIFY NEGATIVE CONTINUITY TESTS")

negative_tests = 0
negative_names = []


def reject(name, callback, expected_error):
    global negative_tests

    try:
        callback()
    except expected_error:
        negative_tests += 1
        negative_names.append(name)
        print("PASS:", name)
    else:
        raise AssertionError(
            "Invalid input accepted: " + name
        )


def modified_bundle(key, replacement):
    changed = {
        name: tensor.clone()
        for name, tensor in observations.items()
    }

    changed[key] = replacement

    return replace(
        bundle,
        observations=changed,
    )


def verify_modified(key, replacement):
    verify_bound_tensor_continuity(
        modified_bundle(key, replacement)
    )


camera = "observation.images.image"
wrist = "observation.images.image2"
state = "observation.state"

reject(
    "modified agent camera",
    lambda: verify_modified(
        camera, observations[camera] + 0.01
    ),
    ValueError,
)

reject(
    "modified wrist camera",
    lambda: verify_modified(
        wrist, observations[wrist] + 0.01
    ),
    ValueError,
)

reject(
    "modified robot state",
    lambda: verify_modified(
        state, observations[state] + 0.25
    ),
    ValueError,
)

reject(
    "missing camera",
    lambda: verify_bound_tensor_continuity(
        replace(
            bundle,
            observations={
                k: v for k, v in observations.items()
                if k != camera
            },
        )
    ),
    ValueError,
)

reject(
    "expert action injected",
    lambda: verify_bound_tensor_continuity(
        replace(
            bundle,
            observations={
                **observations,
                "action": torch.zeros(1, 50, 7),
            },
        )
    ),
    ValueError,
)

reject(
    "gold reasoning injected",
    lambda: verify_bound_tensor_continuity(
        replace(
            bundle,
            observations={
                **observations,
                "gold_reasoning": torch.zeros(1, 5),
            },
        )
    ),
    ValueError,
)

reject(
    "future observation injected",
    lambda: verify_bound_tensor_continuity(
        replace(
            bundle,
            observations={
                **observations,
                "next_observation": torch.zeros(1, 8),
            },
        )
    ),
    ValueError,
)

reject(
    "unverified task injected",
    lambda: verify_bound_tensor_continuity(
        replace(
            bundle,
            observations={
                **observations,
                "task": ["untrusted instruction"],
            },
        )
    ),
    ValueError,
)

reject(
    "wrong image shape",
    lambda: verify_modified(
        camera, torch.zeros(1, 3, 128, 128)
    ),
    ValueError,
)

reject(
    "wrong robot state dtype",
    lambda: verify_modified(
        state, observations[state].double()
    ),
    ValueError,
)

nonfinite_state = observations[state].clone()
nonfinite_state[0, 0] = float("nan")

reject(
    "nonfinite robot state",
    lambda: verify_modified(state, nonfinite_state),
    ValueError,
)

reject(
    "incorrect tensor digest",
    lambda: verify_bound_tensor_continuity(
        replace(bundle, tensor_sha256="0" * 64)
    ),
    ValueError,
)

reject(
    "forged source episode",
    lambda: verify_bound_tensor_continuity(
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
    "forged source timestep",
    lambda: verify_bound_tensor_continuity(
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

reject(
    "forged metadata fingerprint",
    lambda: verify_bound_tensor_continuity(
        replace(bundle, metadata_sha256="0" * 64)
    ),
    ValueError,
)

reject(
    "altered preprocessing contract",
    lambda: verify_bound_tensor_continuity(
        replace(bundle, preprocessing="unknown_transform")
    ),
    ValueError,
)

forged = {
    key: value.clone()
    for key, value in observations.items()
}

forged[camera] = forged[camera] + 0.02

forged_bundle = replace(
    bundle,
    observations=forged,
    tensor_sha256=tensor_fingerprint(forged),
)

reject(
    "forged tensors with matching recomputed digest",
    lambda: verify_bound_tensor_continuity(forged_bundle),
    ValueError,
)

require(
    negative_tests == 17,
    "Expected seventeen negative tests"
)


section("4. SELECT SAFE GPU CONFIGURATION")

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

torch.manual_seed(2803)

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

original_hooks = len(projection._forward_hooks)

print("PASS: frozen diagnostic projection and adapter initialized")


section("5. VERIFY GUARDED GPU INFERENCE BOUNDARY")

# Diagnostic text only. This is NOT an authenticated
# runtime instruction and is NOT gold reasoning.
diagnostic_instruction = "pick up the black bowl"

batch = {
    **{
        key: value.to(device)
        for key, value in observations.items()
    },
    "task": [diagnostic_instruction],
}

temporal_boundary = TemporalProvenanceBoundary

stamps = temporal_boundary.make_untrusted_claims(
    batch,
    episode_id=episode_id,
    timestep=timestep,
)

guard_tests = 0


def deny(name, candidate_batch, candidate_stamps,
         reasoning_ids=None):
    global guard_tests

    try:
        with guarded_temporal_adapter_injection(
            projection,
            adapter,
            candidate_batch,
            candidate_stamps,
            claimed_episode_id=episode_id,
            claimed_timestep=timestep,
            reasoning_ids=reasoning_ids,
        ):
            raise AssertionError(
                "Unauthorized adapter guard entered"
            )

    except (PermissionError, ValueError, TypeError):
        pass

    else:
        raise AssertionError(
            "Unauthorized conditioning accepted: " + name
        )

    require(
        len(projection._forward_hooks) == original_hooks,
        "Rejected request installed a forward hook"
    )

    guard_tests += 1
    print("PASS:", name)


deny(
    "real dataset tensors still not authorized",
    batch,
    stamps,
)

changed = dict(batch)
changed[state] = torch.ones(1, 8, device=device)

deny(
    "modified robot state denied",
    changed,
    stamps,
)

changed = dict(batch)
changed["gold_reasoning"] = torch.zeros(
    1, 5, device=device
)

deny(
    "gold reasoning injection denied",
    changed,
    stamps,
)

deny(
    "external reasoning IDs denied",
    batch,
    stamps,
    reasoning_ids=torch.zeros(
        1, 5, dtype=torch.long, device=device
    ),
)

recomputed = temporal_boundary.make_untrusted_claims(
    batch,
    episode_id=episode_id,
    timestep=timestep,
)

deny(
    "matching self-attested stamps still denied",
    batch,
    recomputed,
)

require(guard_tests == 5, "Guard test count mismatch")


section("6. VERIFY GPU PARAMETER INTEGRITY")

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
    len(projection._forward_hooks) == original_hooks,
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

print("PASS: projection output exactly unchanged")
print("PASS: projection and adapter parameters unchanged")
print("PASS: no unexpected hooks or gradients")


section("7. SAVE EXPERIMENT EVIDENCE")

report = {
    "research_day": 28,
    "block": 3,
    "catchup_reporting_date": "2026-10-13",
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "BOUND_TENSOR_GPU_TESTS_PASSED",
    "source_kind": "local_descriptor_bound_libero_hdf5",
    "source_episode": episode_id,
    "source_timestep": timestep,
    "source_observation_sha256":
        bundle.source_receipt.observation_sha256,
    "metadata_sha256": bundle.metadata_sha256,
    "policy_tensor_sha256": bundle.tensor_sha256,
    "descriptor_bound_reread_consistent": True,
    "tensor_preprocessing_consistent": True,
    "metadata_fingerprint_consistent": True,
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
    "runtime_instruction_authenticated": False,
    "non_oracle_generator_verified": False,
    "global_adapter_integration_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded": False,
    "native_action_loss_used": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "g5_status": "UNVERIFIED",
    "g6_status": "UNVERIFIED",
    "g7_status": "UNVERIFIED",
    "training_readiness": False,
}

REPORT.parent.mkdir(parents=True, exist_ok=True)

require(
    not REPORT.exists(),
    "Block 3 evidence already exists"
)

REPORT.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: research evidence saved")
print("Continuity negative tests:", negative_tests)
print("GPU guard tests:", guard_tests)
print("Device:", device)
print("Training performed: NO")
print("Optimizer steps: ZERO")
print("G5/G6/G7: UNVERIFIED")
print("Block 3: TESTED; GIT CLOSURE PENDING")

section("DAY 28 BLOCK 3 TEST COMPLETE")
