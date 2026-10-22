"""Day 29 Block 3: observation-instruction continuity and GPU guard."""

from pathlib import Path
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.bound_instruction_contract import (
    _fingerprint_binding,
    read_local_observation_instruction,
)
from src.reasoning.bound_instruction_tensor_boundary import (
    build_instruction_tensor_audit,
    verify_instruction_tensor_audit,
    require_authorized_reasoning_input,
)
from src.reasoning.libero_tensor_bridge import tensor_fingerprint
from src.reasoning.learned_state_adapter import ReasoningStateAdapter
from src.reasoning.temporal_provenance import TemporalProvenanceBoundary
from src.reasoning.temporal_adapter_guard import (
    guarded_temporal_adapter_injection,
)


BASELINE = "bc5b5d6"

REPORT = (
    ROOT /
    "outputs/day29/03_instruction_tensor_gpu.json"
)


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


def parameter_sha256(module):
    digest = sha256()

    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()

        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()


section("DAY 29 BLOCK 3 — INSTRUCTION-TENSOR GPU SAFETY")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 commit"
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository not synchronized"
)

expected = {
    "?? src/reasoning/bound_instruction_tensor_boundary.py",
    "?? experiments/day29/03_verify_instruction_tensor_gpu.py",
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

require(
    not REPORT.exists(),
    "Evidence already exists"
)

print("PASS: Block 2 baseline and artifact scope")


section("1. LOAD REAL LIBERO OBSERVATION-INSTRUCTION RECORD")

previous = json.loads(
    (
        ROOT /
        "outputs/day29/02_instruction_contract_verification.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"] ==
    "LOCAL_INSTRUCTION_CONTRACT_TESTS_PASSED",
    "Block 2 evidence not verified"
)

task_file = previous["task_file"]
episode = previous["episode_id"]
timestep = previous["timestep"]

record = read_local_observation_instruction(
    task_file,
    episode,
    timestep,
)

bundle = build_instruction_tensor_audit(record)

obs = bundle.observations

require(
    set(obs) == {
        "observation.images.image",
        "observation.images.image2",
        "observation.state",
    },
    "Unexpected model observation fields"
)

require(
    obs["observation.images.image"].shape ==
    (1, 3, 256, 256),
    "Agent camera shape mismatch"
)

require(
    obs["observation.images.image2"].shape ==
    (1, 3, 256, 256),
    "Wrist camera shape mismatch"
)

require(
    obs["observation.state"].shape == (1, 8),
    "Robot state shape mismatch"
)

require(
    all(
        value.dtype == torch.float32
        and not value.requires_grad
        for value in obs.values()
    ),
    "Invalid tensor dtype or gradient state"
)

require(
    record.local_binding_sha256 ==
    previous["local_binding_sha256"],
    "Instruction binding differs from Block 2"
)

print("PASS: actual TRAIN record loaded")
print("PASS: two image tensors [1,3,256,256]")
print("PASS: robot state tensor [1,8]")
print("PASS: instruction metadata excluded from tensors")


section("2. VERIFY FRESH SOURCE-TO-TENSOR CONTINUITY")

decision = verify_instruction_tensor_audit(bundle)

for field in (
    "observation_instruction_local_consistency",
    "record_to_tensor_continuity",
    "fresh_hdf5_tensor_continuity",
    "instruction_excluded_from_observation_dictionary",
):
    require(
        decision[field] is True,
        "Continuity verification failed: " + field
    )

for field in (
    "independent_dataset_authenticated",
    "physical_capture_time_verified",
    "runtime_instruction_authenticated",
    "non_oracle_reasoning_generator_verified",
    "adapter_conditioning_authorized",
):
    require(
        decision[field] is False,
        "Unsupported scientific assertion: " + field
    )

print("PASS: contract-to-tensor continuity verified")
print("PASS: fresh descriptor-bound HDF5 reread agrees")
print("PASS: instruction remains unauthenticated")


section("3. NEGATIVE TENSOR AND METADATA TESTS")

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
            "Invalid bundle accepted: " + name
        )


def changed_tensors(key=None, value=None, remove=None,
                    extra=None, recompute=False):
    changed = {
        k: tensor.clone()
        for k, tensor in obs.items()
    }

    if key is not None:
        changed[key] = value

    if remove is not None:
        del changed[remove]

    if extra is not None:
        changed.update(extra)

    result = replace(
        bundle,
        observations=changed,
    )

    if recompute:
        result = replace(
            result,
            tensor_sha256=tensor_fingerprint(changed)
        )

    return result


camera = "observation.images.image"
wrist = "observation.images.image2"
state = "observation.state"

reject(
    "modified agent camera",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(camera, obs[camera] + 0.01)
    ),
    ValueError,
)

reject(
    "modified wrist camera",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(wrist, obs[wrist] + 0.01)
    ),
    ValueError,
)

reject(
    "modified robot state",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(state, obs[state] + 0.25)
    ),
    ValueError,
)

reject(
    "missing camera",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(remove=camera)
    ),
    ValueError,
)

reject(
    "unverified task injected",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(
            extra={"task": ["untrusted command"]}
        )
    ),
    ValueError,
)

reject(
    "expert action injected",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(
            extra={"action": torch.zeros(1, 50, 7)}
        )
    ),
    ValueError,
)

reject(
    "gold reasoning injected",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(
            extra={"gold_reasoning": torch.zeros(1, 5)}
        )
    ),
    ValueError,
)

reject(
    "future observation injected",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(
            extra={"next_observation": torch.zeros(1, 8)}
        )
    ),
    ValueError,
)

reject(
    "wrong image shape",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(
            camera, torch.zeros(1, 3, 128, 128)
        )
    ),
    ValueError,
)

reject(
    "wrong robot-state dtype",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(state, obs[state].double())
    ),
    ValueError,
)

bad_state = obs[state].clone()
bad_state[0, 0] = float("nan")

reject(
    "nonfinite robot state",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(state, bad_state)
    ),
    ValueError,
)

reject(
    "invalid tensor fingerprint",
    lambda: verify_instruction_tensor_audit(
        replace(bundle, tensor_sha256="0" * 64)
    ),
    ValueError,
)

reject(
    "forged tensors with recomputed fingerprint",
    lambda: verify_instruction_tensor_audit(
        changed_tensors(
            camera,
            obs[camera] + 0.02,
            recompute=True,
        )
    ),
    ValueError,
)

reject(
    "forged metadata fingerprint",
    lambda: verify_instruction_tensor_audit(
        replace(bundle, metadata_sha256="0" * 64)
    ),
    ValueError,
)

reject(
    "unsupported preprocessing",
    lambda: verify_instruction_tensor_audit(
        replace(bundle, preprocessing="unknown")
    ),
    ValueError,
)


section("4. NEGATIVE INSTRUCTION-CONTRACT TESTS")

metadata = record.metadata_audit
receipt = record.source_receipt

altered_metadata = replace(
    metadata,
    language_instruction="move the red bowl",
)

altered_record = replace(
    record,
    metadata_audit=altered_metadata,
)

reject(
    "substituted instruction metadata",
    lambda: verify_instruction_tensor_audit(
        replace(
            bundle,
            local_record=altered_record,
        )
    ),
    ValueError,
)

forged_record = replace(
    altered_record,
    local_binding_sha256=_fingerprint_binding(
        receipt,
        altered_metadata,
    ),
)

reject(
    "substituted instruction and recomputed binding",
    lambda: verify_instruction_tensor_audit(
        replace(bundle, local_record=forged_record)
    ),
    ValueError,
)

reject(
    "substituted episode ID",
    lambda: verify_instruction_tensor_audit(
        replace(
            bundle,
            local_record=replace(
                record,
                source_receipt=replace(
                    receipt,
                    episode_id="demo_99999",
                ),
            ),
        )
    ),
    ValueError,
)

reject(
    "substituted source timestep",
    lambda: verify_instruction_tensor_audit(
        replace(
            bundle,
            local_record=replace(
                record,
                source_receipt=replace(
                    receipt,
                    timestep=100000,
                ),
            ),
        )
    ),
    ValueError,
)

reject(
    "false instruction authorization",
    lambda: verify_instruction_tensor_audit(
        replace(
            bundle,
            local_record=replace(
                record,
                metadata_audit=replace(
                    metadata,
                    runtime_instruction_authenticated=True,
                ),
            ),
        )
    ),
    PermissionError,
)

reject(
    "unauthorized reasoning-input request",
    lambda: require_authorized_reasoning_input(bundle),
    PermissionError,
)

require(
    negative_tests == 21,
    "Expected twenty-one negative tests"
)


section("5. SELECT SAFE GPU CONFIGURATION")

device = "cpu"

gpu = {
    "cuda_available": torch.cuda.is_available(),
}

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

torch.manual_seed(2903)

projection = torch.nn.Linear(8, 960).to(device)
projection.requires_grad_(False)
projection.eval()

adapter = ReasoningStateAdapter(
    vocab_sizes=(5, 4, 5, 6, 5),
    hidden_size=960,
).to(device)

adapter.requires_grad_(False)
adapter.eval()

projection_before = parameter_sha256(projection)
adapter_before = parameter_sha256(adapter)

with torch.inference_mode():
    output_before = projection(
        obs[state].to(device)
    ).detach().clone()

original_hooks = len(projection._forward_hooks)

print("PASS: frozen diagnostic GPU modules initialized")


section("6. VERIFY GUARDED INFERENCE ISOLATION")

# We deliberately use HDF5 metadata only as diagnostic
# text. Its agreement with the local record does not
# authenticate it as a runtime command.
diagnostic_instruction = (
    record.metadata_audit.language_instruction
)

batch = {
    **{
        key: value.to(device)
        for key, value in obs.items()
    },
    "task": [diagnostic_instruction],
}

stamps = TemporalProvenanceBoundary.make_untrusted_claims(
    batch,
    episode_id=episode,
    timestep=timestep,
)

guard_tests = 0
guard_names = []


def deny(name, candidate_batch, candidate_stamp,
         reasoning_ids=None):
    global guard_tests

    try:
        with guarded_temporal_adapter_injection(
            projection,
            adapter,
            candidate_batch,
            candidate_stamp,
            claimed_episode_id=episode,
            claimed_timestep=timestep,
            reasoning_ids=reasoning_ids,
        ):
            raise AssertionError(
                "Unauthorized conditioning entered guard"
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
    guard_names.append(name)
    print("PASS:", name)


deny(
    "locally consistent instruction remains unauthorized",
    batch,
    stamps,
)

modified = dict(batch)
modified["task"] = ["untrusted substituted instruction"]

deny(
    "substituted instruction denied",
    modified,
    stamps,
)

modified = dict(batch)
modified[state] = torch.ones(1, 8, device=device)

deny(
    "substituted observation denied",
    modified,
    stamps,
)

modified = dict(batch)
modified["gold_reasoning"] = torch.zeros(
    1, 5,
    device=device,
)

deny(
    "gold reasoning injection denied",
    modified,
    stamps,
)

deny(
    "external reasoning IDs denied",
    batch,
    stamps,
    reasoning_ids=torch.zeros(
        1, 5,
        dtype=torch.long,
        device=device,
    ),
)

forged_stamps = (
    TemporalProvenanceBoundary.make_untrusted_claims(
        batch,
        episode_id=episode,
        timestep=timestep,
    )
)

deny(
    "matching self-attested metadata remains denied",
    batch,
    forged_stamps,
)

require(guard_tests == 6, "Expected six guard tests")


section("7. VERIFY GPU MODULE INTEGRITY")

with torch.inference_mode():
    output_after = projection(
        obs[state].to(device)
    ).detach().clone()

require(
    torch.equal(output_before, output_after),
    "Projection output changed"
)

require(
    parameter_sha256(projection) == projection_before,
    "Projection parameters changed"
)

require(
    parameter_sha256(adapter) == adapter_before,
    "Adapter parameters changed"
)

require(
    len(projection._forward_hooks) == original_hooks,
    "Unexpected forward hooks"
)

require(
    all(
        parameter.grad is None
        for parameter in projection.parameters()
    ),
    "Unexpected projection gradients"
)

require(
    all(
        parameter.grad is None
        for parameter in adapter.parameters()
    ),
    "Unexpected adapter gradients"
)

print("PASS: projection output unchanged")
print("PASS: projection and adapter parameters unchanged")
print("PASS: no unexpected hooks or gradients")


section("8. VERIFY RESEARCH RESTRICTIONS")

require(
    record.metadata_audit.policy_instruction_authorized
    is False,
    "Policy instruction incorrectly authorized"
)

require(
    record.source_receipt.reasoning_conditioning_authorized
    is False,
    "Reasoning conditioning incorrectly authorized"
)

require(
    set(obs) == {
        "observation.images.image",
        "observation.images.image2",
        "observation.state",
    },
    "Forbidden input entered observation bridge"
)

print("PASS: instruction remains diagnostic-only")
print("PASS: expert actions and gold reasoning excluded")
print("PASS: adapter conditioning remains DENIED")
print("Full SmolVLA inference: NO")
print("Model training: NO")
print("Optimizer steps: ZERO")


section("9. SAVE EXPERIMENT EVIDENCE")

report = {
    "research_day": 29,
    "block": 3,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "INSTRUCTION_TENSOR_GPU_TESTS_PASSED",
    "source_kind": "descriptor_bound_local_libero_hdf5",
    "source_episode": episode,
    "source_timestep": timestep,
    "source_observation_sha256":
        record.source_receipt.observation_sha256,
    "problem_info_sha256":
        record.metadata_audit.problem_info_sha256,
    "local_binding_sha256":
        record.local_binding_sha256,
    "policy_tensor_sha256":
        bundle.tensor_sha256,
    "record_to_tensor_consistent": True,
    "fresh_hdf5_reread_consistent": True,
    "task_instruction_excluded_from_observations": True,
    "negative_tests_passed": negative_tests,
    "negative_test_names": negative_names,
    "compute_device": device,
    "gpu_details": gpu,
    "guard_negative_tests_passed": guard_tests,
    "guard_negative_test_names": guard_names,
    "guard_denied_all_tested_requests": True,
    "projection_output_unchanged": True,
    "projection_parameters_unchanged": True,
    "adapter_parameters_unchanged": True,
    "unexpected_forward_hooks": 0,
    "parameter_gradients_absent": True,
    "independent_dataset_authenticated": False,
    "physical_capture_time_verified": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_integration_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded": False,
    "native_action_loss_used": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "g5_status": "UNVERIFIED",
    "g6_status": "UNVERIFIED",
    "g7_status": "UNVERIFIED",
}

require(not REPORT.exists(), "Evidence already exists")

REPORT.parent.mkdir(parents=True, exist_ok=True)

REPORT.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: research evidence saved")
print("Negative continuity tests:", negative_tests)
print("GPU guard tests:", guard_tests)
print("Compute device:", device)
print("Original dataset authenticity: UNVERIFIED")
print("Runtime instruction provenance: UNVERIFIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Block 3: TESTED; GIT CLOSURE PENDING")

section("DAY 29 BLOCK 3 TEST COMPLETE")
