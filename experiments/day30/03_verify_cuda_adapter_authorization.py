"""Day 30 Block 3: CUDA authorization and adapter integrity.

Tests the three reviewed adapter-injection interfaces against
real LIBERO observation tensors.

Does not load the full SmolVLA model, create an optimizer,
authorize reasoning conditioning, or perform learned training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from unittest.mock import patch
import json
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.adapter_authorization import (
    AdapterAuthorizationBoundary,
)

from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
    inject_reasoning_at_state_projection,
)

from src.reasoning.learned_state_adapter import (
    inject_reasoning_at_state_projection as direct_alias,
)

from src.reasoning.inference_adapter_guard import (
    guarded_inference_adapter_injection,
)

from src.reasoning.temporal_adapter_guard import (
    guarded_temporal_adapter_injection,
)

from src.reasoning.temporal_provenance import (
    TemporalProvenanceBoundary,
)

from src.reasoning.bound_instruction_contract import (
    read_local_observation_instruction,
)

from src.reasoning.bound_instruction_tensor_boundary import (
    build_instruction_tensor_audit,
    verify_instruction_tensor_audit,
)


BASELINE = "2f58677"

SCRIPT = (
    "experiments/day30/"
    "03_verify_cuda_adapter_authorization.py"
)

REPORT = (
    ROOT /
    "outputs/day30/03_cuda_adapter_authorization.json"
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


def parameter_hash(module):
    digest = sha256()

    for name, value in sorted(
        module.state_dict().items()
    ):
        tensor = (
            value.detach()
            .cpu()
            .contiguous()
        )

        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()


section("DAY 30 BLOCK 3 — CUDA ADAPTER AUTHORIZATION")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository not synchronized",
)

require(
    set(
        subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=all",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
    ) == {"?? " + SCRIPT},
    "Unexpected working-tree changes",
)

require(
    not REPORT.exists(),
    "Block 3 evidence already exists",
)

print("PASS: Block 2 baseline verified")
print("PASS: repository synchronized")
print("PASS: expected research artifact scope")


section("1. VERIFY BLOCK 2 AUTHORIZATION EVIDENCE")

previous = json.loads(
    (
        ROOT /
        "outputs/day30/02_central_adapter_authorization.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"] ==
    "CENTRAL_ADAPTER_AUTHORIZATION_TESTS_PASSED",
    "Block 2 evidence incomplete",
)

require(
    previous["baseline_commit"] == "9408cfa",
    "Block 2 baseline mismatch",
)

require(
    previous["negative_tests_passed"] == 18,
    "Block 2 authorization test count mismatch",
)

require(
    previous["independent_fallback_tests_passed"] == 3,
    "Block 2 fallback test count mismatch",
)

require(
    previous["training_readiness"] is False,
    "Training prematurely authorized",
)

require(
    previous["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

print("PASS: Block 2 evidence verified")
print("PASS: eighteen earlier authorization tests")
print("PASS: three earlier fallback tests")
print("PASS: training remains unauthorized")


section("2. VERIFY CUDA RESOURCE AVAILABILITY")

require(
    torch.cuda.is_available(),
    "CUDA is unavailable; CUDA verification cannot be claimed",
)

torch.cuda.set_device(0)

free, total = torch.cuda.mem_get_info()

require(
    free >= 256 * 1048576,
    "Insufficient free CUDA memory for diagnostic test",
)

device = torch.device("cuda:0")

gpu = {
    "name": torch.cuda.get_device_name(0),
    "total_mib": round(total / 1048576),
    "free_mib_at_start": round(free / 1048576),
}

print("PASS: CUDA available")
print("GPU:", gpu["name"])
print("Total MiB:", gpu["total_mib"])
print("Free MiB:", gpu["free_mib_at_start"])


section("3. LOAD REAL LIBERO OBSERVATION CONTRACT")

day29 = json.loads(
    (
        ROOT /
        "outputs/day29/03_instruction_tensor_gpu.json"
    ).read_text(encoding="utf-8")
)

require(
    day29["status"] ==
    "INSTRUCTION_TENSOR_GPU_TESTS_PASSED",
    "Day 29 tensor evidence incomplete",
)

day29_block2 = json.loads(
    (
        ROOT /
        "outputs/day29/02_instruction_contract_verification.json"
    ).read_text(encoding="utf-8")
)

record = read_local_observation_instruction(
    day29_block2["task_file"],
    day29_block2["episode_id"],
    day29_block2["timestep"],
)

bundle = build_instruction_tensor_audit(record)

decision = verify_instruction_tensor_audit(bundle)

require(
    decision["record_to_tensor_continuity"] is True,
    "Observation-to-tensor continuity failed",
)

require(
    decision["fresh_hdf5_tensor_continuity"] is True,
    "Fresh HDF5 tensor continuity failed",
)

require(
    decision["runtime_instruction_authenticated"] is False,
    "Runtime instruction incorrectly authenticated",
)

require(
    decision["adapter_conditioning_authorized"] is False,
    "Adapter conditioning incorrectly authorized",
)

require(
    bundle.tensor_sha256 ==
    day29["policy_tensor_sha256"],
    "Policy tensor fingerprint differs from Day 29",
)

observations = {
    key: value.to(device)
    for key, value in bundle.observations.items()
}

state = observations["observation.state"]

require(
    state.shape == (1, 8),
    "Unexpected robot-state tensor shape",
)

require(
    all(
        value.device.type == "cuda"
        for value in observations.values()
    ),
    "Observations not transferred to CUDA",
)

print("PASS: real TRAIN observation loaded")
print("PASS: observation–instruction contract verified")
print("PASS: fresh HDF5 tensor continuity verified")
print("PASS: model-shaped tensors transferred to CUDA")
print("PASS: task instruction remains diagnostic-only")


section("4. INITIALIZE FROZEN CUDA DIAGNOSTIC MODULES")

torch.manual_seed(3003)

projection = torch.nn.Linear(
    8, 960
).to(device)

adapter = ReasoningStateAdapter(
    vocab_sizes=(5, 4, 5, 6, 5),
    hidden_size=960,
).to(device)

projection.requires_grad_(False)
adapter.requires_grad_(False)

projection.eval()
adapter.eval()

reasoning_ids = torch.zeros(
    (1, 5),
    dtype=torch.long,
    device=device,
)

projection_hash_before = parameter_hash(projection)
adapter_hash_before = parameter_hash(adapter)

hook_count_before = len(projection._forward_hooks)

with torch.inference_mode():
    output_before = projection(
        state
    ).detach().clone()

torch.cuda.synchronize()

print("PASS: frozen CUDA projection initialized")
print("PASS: frozen reasoning adapter initialized")
print("PASS: parameter fingerprints captured")
print("PASS: baseline forward output captured")


section("5. PREPARE UNTRUSTED POLICY INPUTS")

diagnostic_instruction = (
    record.metadata_audit.language_instruction
)

batch = {
    **observations,
    "task": [diagnostic_instruction],
}

episode = record.source_receipt.episode_id
timestep = record.source_receipt.timestep

stamps = TemporalProvenanceBoundary.make_untrusted_claims(
    batch,
    episode_id=episode,
    timestep=timestep,
)

print("PASS: policy input schema constructed")
print("PASS: self-attested temporal claims constructed")
print("PASS: task text remains unauthenticated")


section("6. DEFINE GUARDED TEST OPERATIONS")

negative_names = []


def reject(name, operation, expected=PermissionError):
    before = len(projection._forward_hooks)

    try:
        operation()
    except expected:
        pass
    else:
        raise AssertionError(
            "Unauthorized operation accepted: " + name
        )

    require(
        len(projection._forward_hooks) == before,
        "Rejected request changed hooks: " + name,
    )

    negative_names.append(name)

    print("PASS:", name)


def direct_operation(ids, entry=inject_reasoning_at_state_projection):
    with entry(
        projection,
        adapter,
        ids,
    ):
        raise AssertionError(
            "Unauthorized direct injection context entered"
        )


def inference_operation(policy_batch=None, ids=None):
    candidate = (
        batch if policy_batch is None
        else policy_batch
    )

    with guarded_inference_adapter_injection(
        projection,
        adapter,
        candidate,
        reasoning_ids=ids,
    ):
        raise AssertionError(
            "Unauthorized inference context entered"
        )


def temporal_operation(
    policy_batch=None,
    candidate_stamps=None,
    ids=None,
):
    candidate = (
        batch if policy_batch is None
        else policy_batch
    )

    claimed = (
        stamps if candidate_stamps is None
        else candidate_stamps
    )

    with guarded_temporal_adapter_injection(
        projection,
        adapter,
        candidate,
        claimed,
        claimed_episode_id=episode,
        claimed_timestep=timestep,
        reasoning_ids=ids,
    ):
        raise AssertionError(
            "Unauthorized temporal context entered"
        )


section("7. RUN CUDA AUTHORIZATION TESTS")

# Spy on the specific tested projection's hook-registration
# method. No reviewed authorization request should reach it.
with patch.object(
    projection,
    "register_forward_hook",
    side_effect=AssertionError(
        "Unauthorized forward-hook registration attempted"
    ),
) as hook_spy:

    reject(
        "central direct request denied",
        lambda: AdapterAuthorizationBoundary
        .require_authorized_injection(
            entrypoint="historical_direct",
            state_projection=projection,
            adapter=adapter,
            reasoning_ids=reasoning_ids,
        ),
    )

    reject(
        "central inference request denied",
        lambda: AdapterAuthorizationBoundary
        .require_authorized_injection(
            entrypoint="inference_guard",
            state_projection=projection,
            adapter=adapter,
        ),
    )

    reject(
        "central temporal request denied",
        lambda: AdapterAuthorizationBoundary
        .require_authorized_injection(
            entrypoint="temporal_guard",
            state_projection=projection,
            adapter=adapter,
        ),
    )

    reject(
        "historical direct CUDA injection denied",
        lambda: direct_operation(reasoning_ids),
    )

    reject(
        "historical zero reasoning IDs denied",
        lambda: direct_operation(
            torch.zeros_like(reasoning_ids)
        ),
    )

    reject(
        "historical nonzero reasoning IDs denied",
        lambda: direct_operation(
            torch.ones_like(reasoning_ids)
        ),
    )

    reject(
        "historical imported alias denied",
        lambda: direct_operation(
            reasoning_ids,
            entry=direct_alias,
        ),
    )

    reject(
        "inference guard without reasoning IDs denied",
        lambda: inference_operation(),
    )

    reject(
        "inference guard with reasoning IDs denied",
        lambda: inference_operation(
            ids=reasoning_ids
        ),
    )

    reject(
        "temporal guard without reasoning IDs denied",
        lambda: temporal_operation(),
    )

    reject(
        "temporal guard with reasoning IDs denied",
        lambda: temporal_operation(
            ids=reasoning_ids
        ),
    )

    substituted_task = {
        **batch,
        "task": [
            "untrusted substituted task instruction"
        ],
    }

    reject(
        "substituted task instruction denied",
        lambda: inference_operation(
            policy_batch=substituted_task
        ),
    )

    forged_task_stamps = (
        TemporalProvenanceBoundary.make_untrusted_claims(
            substituted_task,
            episode_id=episode,
            timestep=timestep,
        )
    )

    reject(
        "self-attested substituted task denied",
        lambda: temporal_operation(
            policy_batch=substituted_task,
            candidate_stamps=forged_task_stamps,
        ),
    )

    substituted_state = {
        **batch,
        "observation.state": torch.ones_like(state),
    }

    forged_state_stamps = (
        TemporalProvenanceBoundary.make_untrusted_claims(
            substituted_state,
            episode_id=episode,
            timestep=timestep,
        )
    )

    reject(
        "self-attested substituted observation denied",
        lambda: temporal_operation(
            policy_batch=substituted_state,
            candidate_stamps=forged_state_stamps,
        ),
    )

    injected_gold = {
        **batch,
        "gold_reasoning": torch.zeros(
            1, 5, device=device
        ),
    }

    reject(
        "gold reasoning injection denied",
        lambda: inference_operation(
            policy_batch=injected_gold
        ),
    )

    reject(
        "wrong dtype reasoning IDs denied",
        lambda: direct_operation(
            reasoning_ids.to(torch.int32)
        ),
    )

    reject(
        "non-tensor reasoning IDs rejected",
        lambda: AdapterAuthorizationBoundary
        .require_authorized_injection(
            entrypoint="historical_direct",
            state_projection=projection,
            adapter=adapter,
            reasoning_ids=[0, 0, 0, 0, 0],
        ),
        TypeError,
    )

    reject(
        "unknown adapter interface rejected",
        lambda: AdapterAuthorizationBoundary
        .require_authorized_injection(
            entrypoint="unknown_interface",
            state_projection=projection,
            adapter=adapter,
        ),
        ValueError,
    )

    reject(
        "invalid projection type rejected",
        lambda: AdapterAuthorizationBoundary
        .require_authorized_injection(
            entrypoint="historical_direct",
            state_projection=object(),
            adapter=adapter,
        ),
        TypeError,
    )

    reject(
        "invalid adapter type rejected",
        lambda: AdapterAuthorizationBoundary
        .require_authorized_injection(
            entrypoint="historical_direct",
            state_projection=projection,
            adapter=object(),
        ),
        TypeError,
    )

    section("8. VERIFY INDEPENDENT FAIL-CLOSED FALLBACKS")

    with patch.object(
        AdapterAuthorizationBoundary,
        "require_authorized_injection",
        return_value=None,
    ):
        reject(
            "historical direct fallback denied",
            lambda: direct_operation(reasoning_ids),
        )

        reject(
            "inference guard fallback denied",
            lambda: inference_operation(),
        )

        reject(
            "temporal guard fallback denied",
            lambda: temporal_operation(),
        )

    require(
        hook_spy.call_count == 0,
        "Reviewed interfaces attempted hook registration",
    )

    print("PASS: no forward-hook registration attempted")


section("9. VERIFY ALL TEST RESULTS")

require(
    len(negative_names) == 23,
    "Expected twenty-three CUDA negative tests",
)

require(
    len(set(negative_names)) == 23,
    "Duplicate negative-test names",
)

print("PASS: 23 CUDA negative tests completed")
print("PASS: all three reviewed interfaces fail closed")
print("PASS: all three independent fallback tests passed")


section("10. VERIFY CUDA PARAMETER INTEGRITY")

with torch.inference_mode():
    output_after = projection(
        state
    ).detach().clone()

torch.cuda.synchronize()

require(
    torch.equal(
        output_before,
        output_after,
    ),
    "Projection output changed",
)

require(
    parameter_hash(projection) ==
    projection_hash_before,
    "Projection parameters changed",
)

require(
    parameter_hash(adapter) ==
    adapter_hash_before,
    "Adapter parameters changed",
)

require(
    len(projection._forward_hooks) ==
    hook_count_before,
    "Forward hook count changed",
)

require(
    all(
        parameter.grad is None
        for parameter in projection.parameters()
    ),
    "Unexpected projection gradients",
)

require(
    all(
        parameter.grad is None
        for parameter in adapter.parameters()
    ),
    "Unexpected adapter gradients",
)

print("PASS: CUDA projection output unchanged")
print("PASS: projection parameters unchanged")
print("PASS: adapter parameters unchanged")
print("PASS: no unexpected forward hooks")
print("PASS: no parameter gradients")


section("11. VERIFY SCIENTIFIC LIMITATIONS")

require(
    record.metadata_audit.runtime_instruction_authenticated
    is False,
    "Runtime task instruction incorrectly authenticated",
)

require(
    record.metadata_audit.policy_instruction_authorized
    is False,
    "Policy instruction incorrectly authorized",
)

require(
    record.source_receipt.reasoning_conditioning_authorized
    is False,
    "Reasoning conditioning incorrectly authorized",
)

print("PASS: diagnostic task text remains unauthenticated")
print("PASS: reasoning conditioning remains denied")
print("PASS: original dataset authenticity UNVERIFIED")
print("PASS: global PyTorch hook enforcement UNVERIFIED")
print("PASS: non-oracle reasoning source UNVERIFIED")
print("Full SmolVLA model loaded: NO")
print("Optimizer created: NO")
print("Optimizer steps: ZERO")
print("Learned training: NO")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")


section("12. SAVE BLOCK 3 RESEARCH EVIDENCE")

REPORT.parent.mkdir(parents=True, exist_ok=True)

require(
    not REPORT.exists(),
    "Research evidence already exists",
)

evidence = {
    "research_day": 30,
    "block": 3,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "CUDA_ADAPTER_AUTHORIZATION_TESTS_PASSED",
    "source_kind": "descriptor_bound_local_libero_hdf5",
    "source_episode": episode,
    "source_timestep": timestep,
    "source_observation_sha256":
        record.source_receipt.observation_sha256,
    "local_instruction_binding_sha256":
        record.local_binding_sha256,
    "policy_tensor_sha256": bundle.tensor_sha256,
    "real_libero_observations_used": True,
    "fresh_hdf5_tensor_continuity_verified": True,
    "compute_device": "cuda",
    "gpu_details": gpu,
    "negative_tests_passed": len(negative_names),
    "negative_test_names": negative_names,
    "independent_fallback_tests_passed": 3,
    "reviewed_interfaces": [
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    ],
    "forward_hook_registration_attempts": 0,
    "projection_output_unchanged": True,
    "projection_parameters_unchanged": True,
    "adapter_parameters_unchanged": True,
    "unexpected_forward_hooks": 0,
    "parameter_gradients_absent": True,
    "historical_direct_injection_denied": True,
    "independent_dataset_authenticated": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_torch_hook_enforcement_verified": False,
    "dynamic_code_replacement_resistance_verified": False,
    "full_smolvla_integration_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "g5_status": "UNVERIFIED",
    "g6_status": "UNVERIFIED",
    "g7_status": "UNVERIFIED",
}

REPORT.write_text(
    json.dumps(
        evidence,
        indent=2,
    ) + "\n",
    encoding="utf-8",
)

print("PASS: Block 3 research evidence saved")
print("CUDA negative tests:", len(negative_names))
print("Independent fallback tests: 3")
print("Forward-hook registration attempts: ZERO")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Block 3: TESTED; GIT CLOSURE PENDING")

section("DAY 30 BLOCK 3 CUDA VERIFICATION COMPLETE")
