"""Day 31 Block 3: CUDA instruction provenance and adapter isolation.

Uses real locally bound LIBERO observations and the Day 31
diagnostic provenance contract.

This experiment tests local consistency and fail-closed
adapter interfaces. It does NOT authenticate runtime
instructions, authorize adapter conditioning, or train.
"""

from pathlib import Path
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from unittest.mock import patch
import json
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.reasoning.bound_instruction_contract import (
    read_local_observation_instruction,
)
from src.reasoning.bound_instruction_tensor_boundary import (
    build_instruction_tensor_audit,
    verify_instruction_tensor_audit,
)
from src.reasoning.runtime_instruction_provenance import (
    build_local_diagnostic_claim,
    audit_local_instruction_claim,
    require_authenticated_runtime_instruction,
)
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

BASELINE = "e788693"

SCRIPT = (
    "experiments/day31/"
    "03_verify_cuda_instruction_provenance.py"
)

REPORT = (
    "outputs/day31/"
    "03_cuda_instruction_provenance.json"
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


def git_status():
    # Preserve Git porcelain leading spaces.
    return set(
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
    )


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing research evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def module_hash(module):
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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 31 BLOCK 3 — CUDA INSTRUCTION PROVENANCE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "Repository not synchronized",
)

require(
    git_status() == {"?? " + SCRIPT},
    "Unexpected working-tree changes: "
    + repr(sorted(git_status())),
)

require(
    not (ROOT / REPORT).exists(),
    "Block 3 evidence already exists",
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

print("PASS: Block 2 baseline verified")
print("PASS: repository synchronized")
print("PASS: expected artifact scope")


section("1. VERIFY PREVIOUS RESEARCH EVIDENCE")

block1 = load_json(
    "outputs/day31/01_instruction_acquisition_audit.json"
)

block2 = load_json(
    "outputs/day31/02_runtime_instruction_provenance.json"
)

day30 = load_json(
    "outputs/day30/04_final_gate_review.json"
)

require(
    block1["status"]
    == "INSTRUCTION_ACQUISITION_AUDIT_PASSED",
    "Block 1 audit incomplete",
)

require(
    block2["status"]
    == "LOCAL_RUNTIME_PROVENANCE_CONTRACT_TESTS_PASSED",
    "Block 2 contract tests incomplete",
)

require(
    block2["baseline_commit"] == "ab9b966",
    "Block 2 baseline mismatch",
)

require(
    block2["negative_tests_passed"] == 37,
    "Expected 37 Block 2 negative tests",
)

require(
    block2["adapter_guard_regression_tests"] == 3,
    "Block 2 adapter regression incomplete",
)

require(
    day30["status"]
    == "DAY30_EVIDENCE_REVIEW_PASSED",
    "Day 30 research closure incomplete",
)

require(
    day30[
        "central_deny_by_default_boundary_implemented"
    ] is True,
    "Central authorization boundary not verified",
)

for record in (block1, block2, day30):
    require(
        record["training_readiness"] is False,
        "Training prematurely authorized",
    )

    require(
        record["optimizer_steps"] == 0,
        "Unexpected optimizer steps",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            f"{gate} prematurely promoted",
        )

print("PASS: Day 31 Blocks 1 and 2 verified")
print("PASS: Day 30 authorization evidence verified")
print("PASS: previous 37 negative tests recorded")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("2. VERIFY NVIDIA CUDA DEVICE")

require(
    torch.cuda.is_available(),
    "CUDA unavailable: cannot claim CUDA verification",
)

torch.cuda.set_device(0)
torch.set_num_threads(2)

device = torch.device("cuda:0")

free_bytes, total_bytes = torch.cuda.mem_get_info()

require(
    free_bytes >= 256 * 1048576,
    "Insufficient free GPU memory",
)

gpu = {
    "name": torch.cuda.get_device_name(0),
    "total_mib": round(total_bytes / 1048576),
    "free_mib_at_start": round(
        free_bytes / 1048576
    ),
}

print("PASS: CUDA available")
print("GPU:", gpu["name"])
print("Total MiB:", gpu["total_mib"])
print("Free MiB:", gpu["free_mib_at_start"])


section("3. REOPEN REAL LIBERO TRAIN RECORD")

record = read_local_observation_instruction(
    block1["source_task_file"],
    block1["source_episode"],
    block1["source_timestep"],
)

claim = build_local_diagnostic_claim(record)

local_decision = audit_local_instruction_claim(
    record,
    claim,
)

require(
    local_decision.local_instruction_consistent is True,
    "Local instruction consistency failed",
)

require(
    local_decision.local_observation_consistent is True,
    "Local observation consistency failed",
)

require(
    local_decision.episode_timestep_consistent is True,
    "Episode/timestep claim inconsistent",
)

require(
    local_decision.local_binding_consistent is True,
    "Local instruction binding inconsistent",
)

require(
    local_decision.runtime_instruction_authenticated
    is False,
    "Runtime instruction improperly authenticated",
)

require(
    local_decision.adapter_conditioning_authorized
    is False,
    "Adapter conditioning improperly authorized",
)

for name in (
    "instruction_sha256",
    "observation_sha256",
    "local_binding_sha256",
):
    require(
        getattr(claim, name) == block2[name],
        "Previous fingerprint mismatch: " + name,
    )

print("PASS: real LIBERO TRAIN record reopened")
print("Episode:", claim.episode_id)
print("Timestep:", claim.timestep)
print("PASS: local instruction consistency")
print("PASS: local observation consistency")
print("PASS: previous fingerprints retained")
print("PASS: runtime instruction remains unauthenticated")


section("4. REVERIFY HDF5-TO-TENSOR CONTINUITY")

bundle = build_instruction_tensor_audit(record)

tensor_decision = verify_instruction_tensor_audit(
    bundle
)

require(
    tensor_decision["record_to_tensor_continuity"] is True,
    "Record-to-tensor continuity failed",
)

require(
    tensor_decision["fresh_hdf5_tensor_continuity"] is True,
    "Fresh HDF5 tensor continuity failed",
)

require(
    tensor_decision["runtime_instruction_authenticated"]
    is False,
    "Tensor audit incorrectly authenticated instruction",
)

require(
    tensor_decision["adapter_conditioning_authorized"]
    is False,
    "Tensor audit incorrectly authorized conditioning",
)

day30_cuda = load_json(
    "outputs/day30/03_cuda_adapter_authorization.json"
)

require(
    bundle.tensor_sha256
    == day30_cuda["policy_tensor_sha256"],
    "Policy tensor differs from previous evidence",
)

observations = {
    key: value.to(device)
    for key, value in bundle.observations.items()
}

expected_observation_keys = {
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
}

require(
    set(observations) == expected_observation_keys,
    "Unexpected observation tensor roles",
)

state = observations["observation.state"]

require(
    tuple(state.shape) == (1, 8),
    "Unexpected robot-state shape",
)

for image_key in (
    "observation.images.image",
    "observation.images.image2",
):
    require(
        observations[image_key].ndim == 4
        and observations[image_key].shape[0] == 1
        and observations[image_key].shape[1] == 3,
        "Unexpected image dimensions",
    )

require(
    all(
        value.device.type == "cuda"
        for value in observations.values()
    ),
    "Observations not transferred to CUDA",
)

print("PASS: bound tensor continuity verified")
print("PASS: fresh local HDF5 reread consistent")
print("PASS: policy tensor fingerprint matches prior evidence")
print("PASS: all three observation tensors on CUDA")
print("PASS: HDF5 metadata remains diagnostic-only")


section("5. PREPARE FROZEN CUDA PROJECTION AND ADAPTER")

torch.manual_seed(3103)

projection = torch.nn.Linear(
    8,
    960,
).to(device)

adapter = ReasoningStateAdapter(
    vocab_sizes=(5, 4, 5, 6, 5),
    hidden_size=960,
).to(device)

projection.eval().requires_grad_(False)
adapter.eval().requires_grad_(False)

reasoning_ids = torch.zeros(
    1,
    5,
    dtype=torch.long,
    device=device,
)

projection_before = module_hash(projection)
adapter_before = module_hash(adapter)

hooks_before = len(projection._forward_hooks)

with torch.inference_mode():
    output_before = projection(
        state
    ).detach().clone()

torch.cuda.synchronize()

print("PASS: frozen CUDA projection initialized")
print("PASS: frozen CUDA reasoning adapter initialized")
print("PASS: model fingerprints captured")
print("PASS: baseline projection output captured")


section("6. PREPARE DIAGNOSTIC-ONLY POLICY BATCH")

batch = {
    **observations,
    "task": [claim.instruction],
}

stamps = TemporalProvenanceBoundary.make_untrusted_claims(
    batch,
    episode_id=claim.episode_id,
    timestep=claim.timestep,
)

require(
    claim.claimed_runtime_authenticated is False,
    "Unexpected trusted claim",
)

require(
    claim.external_attestation is None,
    "Unexpected external attestation",
)

require(
    claim.reasoning_labels is None,
    "Unexpected gold reasoning fields",
)

print("PASS: real-observation policy batch prepared")
print("PASS: self-attested temporal stamps prepared")
print("PASS: diagnostic instruction has no trusted attestation")


section("7. DEFINE NEGATIVE TEST HARNESS")

provenance_names = []
adapter_names = []

ALLOWED_REJECTIONS = (
    PermissionError,
    ValueError,
    TypeError,
)


def reject_provenance(name, operation):
    try:
        operation()
    except ALLOWED_REJECTIONS:
        pass
    else:
        raise AssertionError(
            "Provenance claim unexpectedly accepted: " + name
        )

    provenance_names.append(name)
    print("PASS:", name)


def reject_adapter(name, operation):
    current_hooks = len(projection._forward_hooks)

    try:
        operation()
    except ALLOWED_REJECTIONS:
        pass
    else:
        raise AssertionError(
            "Unauthorized adapter request accepted: " + name
        )

    require(
        len(projection._forward_hooks) == current_hooks,
        "Rejected request changed hook count: " + name,
    )

    adapter_names.append(name)
    print("PASS:", name)


def direct_request(
    ids=reasoning_ids,
    entry=inject_reasoning_at_state_projection,
):
    with entry(
        projection,
        adapter,
        ids,
    ):
        raise AssertionError(
            "Direct adapter request entered"
        )


def inference_request(
    candidate_batch=None,
    ids=None,
):
    used_batch = (
        batch
        if candidate_batch is None
        else candidate_batch
    )

    with guarded_inference_adapter_injection(
        projection,
        adapter,
        used_batch,
        reasoning_ids=ids,
    ):
        raise AssertionError(
            "Inference adapter request entered"
        )


def temporal_request(
    candidate_batch=None,
    candidate_stamps=None,
    ids=None,
):
    used_batch = (
        batch
        if candidate_batch is None
        else candidate_batch
    )

    used_stamps = (
        stamps
        if candidate_stamps is None
        else candidate_stamps
    )

    with guarded_temporal_adapter_injection(
        projection,
        adapter,
        used_batch,
        used_stamps,
        claimed_episode_id=claim.episode_id,
        claimed_timestep=claim.timestep,
        reasoning_ids=ids,
    ):
        raise AssertionError(
            "Temporal adapter request entered"
        )


section("8. TEST INSTRUCTION-PROVENANCE SUBSTITUTIONS")

mutations = [
    (
        "caller-selected instruction origin denied",
        {"source_class": "caller_supplied_text"},
    ),
    (
        "offline annotation origin denied",
        {"source_class": "offline_approved_annotation"},
    ),
    (
        "claimed external origin denied",
        {"source_class": "externally_authenticated_source"},
    ),
    (
        "claimed runtime source denied",
        {"source_class": "current_runtime_instruction"},
    ),
    (
        "unknown source classification denied",
        {"source_class": "unknown_source"},
    ),
    (
        "self-declared authentication denied",
        {"claimed_runtime_authenticated": True},
    ),
    (
        "integer authentication assertion denied",
        {"claimed_runtime_authenticated": 1},
    ),
    (
        "forged external attestation denied",
        {"external_attestation": "unverified_signature"},
    ),
    (
        "empty external attestation denied",
        {"external_attestation": ""},
    ),
    (
        "offline gold reasoning labels denied",
        {"reasoning_labels": [0, 0, 0, 0, 0]},
    ),
    (
        "empty offline reasoning dictionary denied",
        {"reasoning_labels": {}},
    ),
    (
        "substituted instruction denied",
        {"instruction": "place the wrong object"},
    ),
    (
        "whitespace-modified instruction denied",
        {"instruction": claim.instruction + " "},
    ),
    (
        "empty instruction denied",
        {"instruction": ""},
    ),
    (
        "null instruction denied",
        {"instruction": None},
    ),
    (
        "instruction fingerprint substitution denied",
        {"instruction_sha256": "0" * 64},
    ),
    (
        "instruction fingerprint case substitution denied",
        {
            "instruction_sha256":
                claim.instruction_sha256.upper()
        },
    ),
    (
        "other episode identity denied",
        {"episode_id": "demo_999"},
    ),
    (
        "empty episode identity denied",
        {"episode_id": ""},
    ),
    (
        "stale timestep denied",
        {"timestep": claim.timestep - 1},
    ),
    (
        "future timestep denied",
        {"timestep": claim.timestep + 1},
    ),
    (
        "boolean timestep denied",
        {"timestep": True},
    ),
    (
        "observation fingerprint substitution denied",
        {"observation_sha256": "0" * 64},
    ),
    (
        "local binding fingerprint substitution denied",
        {"local_binding_sha256": "0" * 64},
    ),
]

for name, replacement in mutations:
    altered = replace(
        claim,
        **replacement,
    )

    reject_provenance(
        name,
        lambda altered=altered:
            audit_local_instruction_claim(
                record,
                altered,
            ),
    )

reject_provenance(
    "dictionary provenance claim denied",
    lambda: audit_local_instruction_claim(
        record,
        dict(claim.__dict__),
    ),
)

reject_provenance(
    "invalid observation record denied",
    lambda: audit_local_instruction_claim(
        {},
        claim,
    ),
)

reject_provenance(
    "valid local claim cannot authenticate runtime",
    lambda: require_authenticated_runtime_instruction(
        record,
        claim,
    ),
)

print(
    "PASS: provenance negative tests:",
    len(provenance_names),
)


section("9. TEST CUDA ADAPTER-INFERENCE ISOLATION")

with patch.object(
    projection,
    "register_forward_hook",
    side_effect=AssertionError(
        "Unauthorized forward-hook registration attempted"
    ),
) as hook_spy:

    reject_adapter(
        "central authorization denies CUDA conditioning",
        lambda: AdapterAuthorizationBoundary
        .require_authorized_injection(
            entrypoint="historical_direct",
            state_projection=projection,
            adapter=adapter,
            reasoning_ids=reasoning_ids,
        ),
    )

    reject_adapter(
        "historical direct CUDA adapter denied",
        direct_request,
    )

    reject_adapter(
        "historical direct imported alias denied",
        lambda: direct_request(entry=direct_alias),
    )

    reject_adapter(
        "zero reasoning IDs denied",
        lambda: direct_request(
            ids=torch.zeros_like(reasoning_ids)
        ),
    )

    reject_adapter(
        "nonzero reasoning IDs denied",
        lambda: direct_request(
            ids=torch.ones_like(reasoning_ids)
        ),
    )

    reject_adapter(
        "inference guard without reasoning IDs denied",
        inference_request,
    )

    reject_adapter(
        "inference guard with reasoning IDs denied",
        lambda: inference_request(ids=reasoning_ids),
    )

    reject_adapter(
        "temporal guard without reasoning IDs denied",
        temporal_request,
    )

    reject_adapter(
        "temporal guard with reasoning IDs denied",
        lambda: temporal_request(ids=reasoning_ids),
    )

    substituted_task = {
        **batch,
        "task": ["unauthorized replacement instruction"],
    }

    reject_adapter(
        "substituted CUDA task instruction denied",
        lambda: inference_request(
            candidate_batch=substituted_task
        ),
    )

    forged_task_stamps = (
        TemporalProvenanceBoundary.make_untrusted_claims(
            substituted_task,
            episode_id=claim.episode_id,
            timestep=claim.timestep,
        )
    )

    reject_adapter(
        "self-attested substituted instruction denied",
        lambda: temporal_request(
            candidate_batch=substituted_task,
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
            episode_id=claim.episode_id,
            timestep=claim.timestep,
        )
    )

    reject_adapter(
        "self-attested substituted observation denied",
        lambda: temporal_request(
            candidate_batch=substituted_state,
            candidate_stamps=forged_state_stamps,
        ),
    )

    injected_gold = {
        **batch,
        "gold_reasoning": torch.zeros(
            1, 5, device=device
        ),
    }

    reject_adapter(
        "CUDA gold reasoning payload denied",
        lambda: inference_request(
            candidate_batch=injected_gold
        ),
    )

    reject_adapter(
        "malformed CUDA reasoning IDs denied",
        lambda: direct_request(
            ids=reasoning_ids.to(torch.float32)
        ),
    )

    section("10. TEST INDEPENDENT DENIAL FALLBACKS")

    with patch.object(
        AdapterAuthorizationBoundary,
        "require_authorized_injection",
        return_value=None,
    ):
        reject_adapter(
            "historical direct fallback denied on CUDA",
            direct_request,
        )

        reject_adapter(
            "inference fallback denied on CUDA",
            inference_request,
        )

        reject_adapter(
            "temporal fallback denied on CUDA",
            temporal_request,
        )

    require(
        hook_spy.call_count == 0,
        "Reviewed interface attempted hook registration",
    )

    print("PASS: zero tested hook-registration attempts")


section("11. VERIFY NEGATIVE TEST COVERAGE")

require(
    len(provenance_names) == 27,
    "Expected 27 provenance negative tests",
)

require(
    len(adapter_names) == 17,
    "Expected 17 adapter isolation negative tests",
)

require(
    len(set(provenance_names)) == len(provenance_names),
    "Duplicate provenance test identity",
)

require(
    len(set(adapter_names)) == len(adapter_names),
    "Duplicate adapter test identity",
)

require(
    len(provenance_names) + len(adapter_names) == 44,
    "Expected 44 total negative tests",
)

print("PASS: 27 provenance negative tests")
print("PASS: 17 adapter authorization negative tests")
print("PASS: 3 independent fallback tests included")
print("PASS: 44 total negative tests")


section("12. VERIFY CUDA PARAMETER AND HOOK INTEGRITY")

with torch.inference_mode():
    output_after = projection(
        state
    ).detach().clone()

torch.cuda.synchronize()

require(
    torch.equal(output_before, output_after),
    "Projection output changed",
)

require(
    module_hash(projection) == projection_before,
    "Projection parameters changed",
)

require(
    module_hash(adapter) == adapter_before,
    "Adapter parameters changed",
)

require(
    len(projection._forward_hooks) == hooks_before,
    "Forward-hook count changed",
)

require(
    all(
        parameter.grad is None
        for parameter in projection.parameters()
    ),
    "Projection gradients detected",
)

require(
    all(
        parameter.grad is None
        for parameter in adapter.parameters()
    ),
    "Adapter gradients detected",
)

print("PASS: CUDA projection output unchanged")
print("PASS: projection parameters unchanged")
print("PASS: adapter parameters unchanged")
print("PASS: no unexpected forward hooks")
print("PASS: no unexpected parameter gradients")


section("13. REVIEW SCIENTIFIC RESTRICTIONS")

require(
    local_decision.external_origin_authenticated is False,
    "Independent instruction origin incorrectly authenticated",
)

require(
    local_decision.runtime_instruction_authenticated is False,
    "Runtime instruction incorrectly authenticated",
)

require(
    local_decision.reasoning_source_verified is False,
    "Reasoning source incorrectly verified",
)

require(
    local_decision.adapter_conditioning_authorized is False,
    "Adapter conditioning incorrectly authorized",
)

print("PASS: diagnostic local consistency only")
print("PASS: independent instruction origin UNVERIFIED")
print("PASS: runtime instruction authentication UNVERIFIED")
print("PASS: non-oracle reasoning source UNVERIFIED")
print("PASS: global adapter enforcement UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: full SmolVLA model NOT loaded")
print("PASS: optimizer NOT created")
print("PASS: optimizer steps ZERO")
print("PASS: learned training NOT performed")


section("14. SAVE BLOCK 3 RESEARCH EVIDENCE")

evidence = {
    "research_day": 31,
    "block": 3,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "CUDA_INSTRUCTION_PROVENANCE_TESTS_PASSED",
    "source_kind": "descriptor_bound_local_libero_hdf5",
    "source_episode": claim.episode_id,
    "source_timestep": claim.timestep,
    "instruction_sha256": claim.instruction_sha256,
    "observation_sha256": claim.observation_sha256,
    "local_binding_sha256": claim.local_binding_sha256,
    "policy_tensor_sha256": bundle.tensor_sha256,
    "real_libero_train_observations_used": True,
    "fresh_hdf5_tensor_continuity_verified": True,
    "local_instruction_consistency_verified": True,
    "local_observation_consistency_verified": True,
    "compute_device": "cuda",
    "gpu_details": gpu,
    "provenance_negative_tests_passed":
        len(provenance_names),
    "provenance_negative_test_names": provenance_names,
    "adapter_negative_tests_passed":
        len(adapter_names),
    "adapter_negative_test_names": adapter_names,
    "total_negative_tests_passed":
        len(provenance_names) + len(adapter_names),
    "independent_fallback_tests_included": 3,
    "reviewed_adapter_interfaces": [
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
    "diagnostic_only_instruction_contract": True,
    "independent_dataset_authenticated": False,
    "external_instruction_origin_authenticated": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_enforcement_verified": False,
    "dynamic_code_replacement_resistance_verified": False,
    "full_smolvla_integration_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

report_path = ROOT / REPORT

require(
    not report_path.exists(),
    "Refusing to overwrite existing evidence",
)

report_path.write_text(
    json.dumps(evidence, indent=2) + "\n",
    encoding="utf-8",
)

require(
    git_status() == {
        "?? " + SCRIPT,
        "?? " + REPORT,
    },
    "Unexpected working-tree changes after experiment",
)

print("PASS: Block 3 structured evidence saved")
print("Provenance negative tests:", len(provenance_names))
print("Adapter negative tests:", len(adapter_names))
print(
    "Total negative tests:",
    len(provenance_names) + len(adapter_names),
)
print("Forward-hook registration attempts: ZERO")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Block 3: TESTED; GIT CLOSURE PENDING")

section("DAY 31 BLOCK 3 CUDA VERIFICATION COMPLETE")
