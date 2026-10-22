"""Day 32 Block 3 — CUDA instruction-acquisition boundary testing.

Reopens real LIBERO TRAIN observations, verifies local tensor
continuity, exercises untrusted acquisition-claim rejection,
and checks authorization isolation on a frozen CUDA projection.

This is NOT a live authenticated acquisition, cryptographic
verification, anti-replay implementation, or learned training.
"""

from pathlib import Path
from dataclasses import replace
from datetime import datetime
from unittest.mock import patch
import ast
import json
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASELINE = "2f05f30"

SCRIPT = (
    "experiments/day32/"
    "03_verify_cuda_instruction_acquisition.py"
)
REPORT = (
    "outputs/day32/"
    "03_cuda_instruction_acquisition.json"
)

from src.reasoning.bound_instruction_contract import (
    read_local_observation_instruction,
)
from src.reasoning.bound_instruction_tensor_boundary import (
    build_instruction_tensor_audit,
    verify_instruction_tensor_audit,
)
from src.reasoning.instruction_acquisition_evidence import (
    build_untrusted_local_acquisition_claim,
    audit_untrusted_acquisition_claim,
    require_authenticated_instruction_acquisition,
)
from src.reasoning.adapter_authorization import (
    AdapterAuthorizationBoundary,
)
from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
    inject_reasoning_at_state_projection,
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


def read_json(relative):
    path = ROOT / relative
    require(
        path.is_file() and not path.is_symlink(),
        "Missing previous evidence: " + relative,
    )
    return json.loads(path.read_text(encoding="utf-8"))


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 32 BLOCK 3 — CUDA ACQUISITION BOUNDARY")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Day 32 Block 2 baseline",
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
    git_status() == {"?? " + SCRIPT},
    "Unexpected working-tree changes: "
    + repr(sorted(git_status())),
)
require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged files",
)
require(
    not (ROOT / REPORT).exists(),
    "Refusing to overwrite existing Block 3 evidence",
)
ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

print("PASS: Block 2 baseline verified")
print("PASS: repository synchronized")
print("PASS: only expected experiment script is untracked")


section("1. VERIFY PRIOR RESEARCH EVIDENCE")

b1 = read_json(
    "outputs/day32/01_instruction_acquisition_audit.json"
)
b2 = read_json(
    "outputs/day32/02_instruction_acquisition_contract.json"
)
day31 = read_json(
    "outputs/day31/04_final_gate_review.json"
)
day31_source = read_json(
    "outputs/day31/01_instruction_acquisition_audit.json"
)
day31_cuda = read_json(
    "outputs/day31/03_cuda_instruction_provenance.json"
)

require(
    b1["status"] ==
    "INSTRUCTION_ACQUISITION_EVIDENCE_AUDIT_PASSED",
    "Block 1 incomplete",
)
require(
    b2["status"] ==
    "FAIL_CLOSED_ACQUISITION_CONTRACT_TESTS_PASSED",
    "Block 2 incomplete",
)
require(
    b1["baseline_commit"] == "a94ce4a",
    "Block 1 baseline mismatch",
)
require(
    b2["baseline_commit"] == "bc9d59b",
    "Block 2 baseline mismatch",
)
require(
    b2["acquisition_negative_tests_passed"] == 51,
    "Expected 51 Block 2 acquisition tests",
)
require(
    b2["adapter_regression_tests_passed"] == 4,
    "Expected four Block 2 adapter regressions",
)
require(
    b2["total_negative_tests_passed"] == 55,
    "Expected 55 total Block 2 tests",
)
require(
    day31["total_negative_tests_passed"] == 81,
    "Day 31 closing evidence mismatch",
)
require(
    day31_cuda["status"] ==
    "CUDA_INSTRUCTION_PROVENANCE_TESTS_PASSED",
    "Previous CUDA research incomplete",
)

for record in (b1, b2, day31):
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

print("PASS: Blocks 1 and 2 research evidence verified")
print("PASS: previous 55 Day 32 negative tests recorded")
print("PASS: Day 31 CUDA reference verified")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("2. VERIFY NVIDIA CUDA ENVIRONMENT")

require(
    torch.cuda.is_available(),
    "CUDA unavailable; cannot claim CUDA verification",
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
    "free_mib_at_start": round(free_bytes / 1048576),
}

print("PASS: CUDA available")
print("GPU:", gpu["name"])
print("Total GPU MiB:", gpu["total_mib"])
print("Free GPU MiB:", gpu["free_mib_at_start"])


section("3. REOPEN REAL LIBERO TRAIN OBSERVATION")

record = read_local_observation_instruction(
    day31_source["source_task_file"],
    day31_source["source_episode"],
    day31_source["source_timestep"],
)

claim = build_untrusted_local_acquisition_claim(record)

decision = audit_untrusted_acquisition_claim(
    record, claim
)

local_claim = claim.local_claim

for field in (
    "instruction_sha256",
    "observation_sha256",
    "local_binding_sha256",
):
    require(
        getattr(local_claim, field) ==
        b2[field] == day31_cuda[field],
        "Source fingerprint mismatch: " + field,
    )

require(
    local_claim.episode_id == "demo_0"
    and local_claim.timestep == 19,
    "Unexpected reference episode or timestep",
)

for field in (
    "local_instruction_consistent",
    "local_observation_consistent",
    "episode_timestep_locally_consistent",
    "local_binding_consistent",
):
    require(
        getattr(decision, field) is True,
        "Local consistency not verified: " + field,
    )

for field in (
    "external_issuer_authenticated",
    "independently_managed_trust_anchor_verified",
    "trusted_session_binding_verified",
    "trusted_freshness_verified",
    "trusted_replay_protection_verified",
    "runtime_instruction_authenticated",
    "non_oracle_reasoning_source_verified",
    "adapter_conditioning_authorized",
):
    require(
        getattr(decision, field) is False,
        "Unsupported security claim: " + field,
    )

print("PASS: real LIBERO TRAIN observation reopened")
print("Episode:", local_claim.episode_id)
print("Timestep:", local_claim.timestep)
print("PASS: instruction/observation fingerprints unchanged")
print("PASS: runtime instruction remains UNVERIFIED")


section("4. VERIFY HDF5-TO-CUDA TENSOR CONTINUITY")

tensor_bundle = build_instruction_tensor_audit(record)

tensor_result = verify_instruction_tensor_audit(
    tensor_bundle
)

require(
    tensor_result["record_to_tensor_continuity"] is True,
    "Record-to-tensor continuity failed",
)
require(
    tensor_result["fresh_hdf5_tensor_continuity"] is True,
    "Fresh HDF5 continuity failed",
)
require(
    tensor_result["runtime_instruction_authenticated"]
    is False,
    "Tensor path incorrectly authenticates instruction",
)
require(
    tensor_result["adapter_conditioning_authorized"]
    is False,
    "Tensor path incorrectly authorizes adapter",
)
require(
    tensor_bundle.tensor_sha256 ==
    day31_cuda["policy_tensor_sha256"],
    "Policy tensor fingerprint differs from Day 31",
)

expected_keys = {
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
}

require(
    set(tensor_bundle.observations) == expected_keys,
    "Unexpected policy observation keys",
)

observations = {
    key: value.detach().to(device)
    for key, value in tensor_bundle.observations.items()
}

for key, value in tensor_bundle.observations.items():
    require(
        observations[key].device.type == "cuda",
        "Observation tensor not on GPU: " + key,
    )
    require(
        torch.equal(
            value.detach().cpu(),
            observations[key].detach().cpu(),
        ),
        "Tensor transfer altered observation: " + key,
    )

state = observations["observation.state"]

require(
    tuple(state.shape) == (1, 8),
    "Unexpected robot state shape",
)

for image_key in (
    "observation.images.image",
    "observation.images.image2",
):
    image_tensor = observations[image_key]
    require(
        image_tensor.ndim == 4
        and image_tensor.shape[0] == 1
        and image_tensor.shape[1] == 3,
        "Unexpected image tensor shape",
    )

print("PASS: descriptor-bound observation continuity")
print("PASS: fresh HDF5 reread continuity")
print("PASS: policy tensor fingerprint unchanged")
print("PASS: two camera tensors and robot state on CUDA")
print("PASS: CPU-to-CUDA tensor values unchanged")


section("5. INITIALIZE FROZEN CUDA COMPONENTS")

torch.manual_seed(3203)

projection = torch.nn.Linear(
    8, 960
).to(device)

adapter = ReasoningStateAdapter(
    vocab_sizes=(5, 4, 5, 6, 5),
    hidden_size=960,
).to(device)

projection.eval().requires_grad_(False)
adapter.eval().requires_grad_(False)

reasoning_ids = torch.zeros(
    1, 5,
    dtype=torch.long,
    device=device,
)

projection_before = [
    parameter.detach().clone()
    for parameter in projection.parameters()
]
adapter_before = [
    parameter.detach().clone()
    for parameter in adapter.parameters()
]

hooks_before = len(projection._forward_hooks)

with torch.inference_mode():
    output_before = projection(state).detach().clone()

torch.cuda.synchronize()

print("PASS: frozen CUDA state projection initialized")
print("PASS: frozen CUDA reasoning adapter initialized")
print("PASS: parameter and output snapshots recorded")
print("PASS: no optimizer created")


section("6. DEFINE TEST REJECTION HARNESSES")

acquisition_test_names = []
adapter_test_names = []


def reject_acquisition(name, operation):
    try:
        operation()
    except (PermissionError, ValueError, TypeError) as error:
        require(
            bool(str(error)),
            "Rejection lacked an explanation: " + name,
        )
    else:
        raise AssertionError(
            "Acquisition claim unexpectedly accepted: " + name
        )

    acquisition_test_names.append(name)
    print("PASS:", name)


def reject_adapter(name, operation):
    before_hooks = len(projection._forward_hooks)

    try:
        operation()
    except (PermissionError, ValueError, TypeError) as error:
        require(
            bool(str(error)),
            "Adapter rejection lacked an explanation: " + name,
        )
    else:
        raise AssertionError(
            "Unauthorized adapter request accepted: " + name
        )

    require(
        len(projection._forward_hooks) == before_hooks,
        "Rejected adapter request changed hooks: " + name,
    )

    adapter_test_names.append(name)
    print("PASS:", name)


section("7. TEST UNTRUSTED EXTERNAL ACQUISITION CLAIMS")

external_mutations = [
    ("untrusted issuer identity", "issuer_id", "robot_controller"),
    ("cross-issuer identity", "issuer_id", "different_issuer"),
    ("empty issuer identity", "issuer_id", ""),
    ("untrusted session", "session_id", "session_alpha"),
    ("cross-session substitution", "session_id", "session_beta"),
    ("empty session identity", "session_id", ""),
    ("caller-selected public key", "issuer_public_key", "self_key"),
    ("empty caller public key", "issuer_public_key", ""),
    ("untrusted signature", "signature", "self_signature"),
    ("empty signature", "signature", ""),
    ("self-attested nonce", "nonce", "nonce_alpha"),
    ("repeated nonce assertion", "nonce", "nonce_alpha_replay"),
    ("empty nonce", "nonce", ""),
    ("claimed issuance time", "issued_at", "2026-10-22T10:00:00Z"),
    ("claimed old issuance time", "issued_at", "2000-01-01T00:00:00Z"),
    ("empty issue time", "issued_at", ""),
    ("claimed expiry time", "expires_at", "2099-01-01T00:00:00Z"),
    ("claimed expired time", "expires_at", "2000-01-01T00:00:00Z"),
    ("empty expiry time", "expires_at", ""),
    ("claimed authentication algorithm", "authentication_method", "ed25519"),
    ("empty authentication method", "authentication_method", ""),
]

for name, field, value in external_mutations:
    altered = replace(claim, **{field: value})

    reject_acquisition(
        name + " rejected",
        lambda altered=altered:
            audit_untrusted_acquisition_claim(record, altered),
    )

for field in (
    "asserted_runtime_authenticated",
    "asserted_fresh",
    "asserted_replay_free",
):
    for value in (True, 1, "true"):
        altered = replace(claim, **{field: value})

        reject_acquisition(
            f"{field}={value!r} rejected",
            lambda altered=altered:
                audit_untrusted_acquisition_claim(record, altered),
        )

for name, gold in (
    ("gold reasoning vector", [0, 0, 0, 0, 0]),
    ("empty gold reasoning dictionary", {}),
    ("empty gold reasoning text", ""),
):
    altered = replace(
        claim,
        offline_gold_reasoning=gold,
    )

    reject_acquisition(
        name + " rejected",
        lambda altered=altered:
            audit_untrusted_acquisition_claim(record, altered),
    )

print(
    "PASS: external acquisition claims rejected:",
    len(acquisition_test_names),
)


section("8. TEST LOCAL INSTRUCTION SUBSTITUTION")

local_mutations = [
    (
        "caller-selected source",
        {"source_class": "caller_supplied_text"},
    ),
    (
        "offline-reference source",
        {"source_class": "offline_approved_annotation"},
    ),
    (
        "claimed external source",
        {"source_class": "externally_authenticated_source"},
    ),
    (
        "claimed runtime source",
        {"source_class": "current_runtime_instruction"},
    ),
    (
        "instruction replacement",
        {"instruction": "move the wrong object"},
    ),
    (
        "instruction whitespace substitution",
        {"instruction": local_claim.instruction + " "},
    ),
    (
        "empty instruction",
        {"instruction": ""},
    ),
    (
        "cross-episode identity",
        {"episode_id": "demo_999"},
    ),
    (
        "empty episode identity",
        {"episode_id": ""},
    ),
    (
        "earlier timestep",
        {"timestep": local_claim.timestep - 1},
    ),
    (
        "later timestep",
        {"timestep": local_claim.timestep + 1},
    ),
    (
        "boolean timestep",
        {"timestep": True},
    ),
    (
        "modified instruction fingerprint",
        {"instruction_sha256": "0" * 64},
    ),
    (
        "modified observation fingerprint",
        {"observation_sha256": "0" * 64},
    ),
    (
        "modified binding fingerprint",
        {"local_binding_sha256": "0" * 64},
    ),
    (
        "local authentication assertion",
        {"claimed_runtime_authenticated": True},
    ),
    (
        "local attestation assertion",
        {"external_attestation": "forged"},
    ),
    (
        "local gold reasoning contamination",
        {"reasoning_labels": [1, 1, 1, 1, 1]},
    ),
]

for name, changes in local_mutations:
    altered_local = replace(local_claim, **changes)
    altered = replace(
        claim,
        local_claim=altered_local,
    )

    reject_acquisition(
        name + " rejected",
        lambda altered=altered:
            audit_untrusted_acquisition_claim(record, altered),
    )

reject_acquisition(
    "dictionary acquisition claim rejected",
    lambda: audit_untrusted_acquisition_claim(
        record, dict(claim.__dict__)
    ),
)

reject_acquisition(
    "invalid embedded local claim rejected",
    lambda: audit_untrusted_acquisition_claim(
        record,
        replace(claim, local_claim={}),
    ),
)

reject_acquisition(
    "invalid source record rejected",
    lambda: audit_untrusted_acquisition_claim(
        {}, claim
    ),
)

reject_acquisition(
    "locally valid claim cannot authenticate runtime",
    lambda: require_authenticated_instruction_acquisition(
        record, claim
    ),
)

require(
    len(acquisition_test_names) == 55,
    "Expected 55 acquisition negative tests; found "
    + str(len(acquisition_test_names)),
)

require(
    len(acquisition_test_names) ==
    len(set(acquisition_test_names)),
    "Duplicate acquisition test identities",
)

print("PASS: 55 acquisition negative tests")
print("PASS: all local instruction substitutions rejected")
print("PASS: unsupported trust and replay claims rejected")
print(
    "NOTE: this does not test a genuine persistent "
    "anti-replay cache"
)


section("9. PREPARE CUDA POLICY BATCH AND TEMPORAL CLAIMS")

batch = {
    **observations,
    "task": [local_claim.instruction],
}

stamps = TemporalProvenanceBoundary.make_untrusted_claims(
    batch,
    episode_id=local_claim.episode_id,
    timestep=local_claim.timestep,
)


def direct_request(ids=reasoning_ids):
    with inject_reasoning_at_state_projection(
        projection, adapter, ids
    ):
        raise AssertionError(
            "Unauthorized direct injection entered"
        )


def inference_request(candidate_batch=None, ids=None):
    supplied_batch = (
        batch if candidate_batch is None else candidate_batch
    )

    with guarded_inference_adapter_injection(
        projection,
        adapter,
        supplied_batch,
        reasoning_ids=ids,
    ):
        raise AssertionError(
            "Unauthorized inference injection entered"
        )


def temporal_request(
    candidate_batch=None,
    candidate_stamps=None,
    ids=None,
):
    supplied_batch = (
        batch if candidate_batch is None else candidate_batch
    )
    supplied_stamps = (
        stamps if candidate_stamps is None else candidate_stamps
    )

    with guarded_temporal_adapter_injection(
        projection,
        adapter,
        supplied_batch,
        supplied_stamps,
        claimed_episode_id=local_claim.episode_id,
        claimed_timestep=local_claim.timestep,
        reasoning_ids=ids,
    ):
        raise AssertionError(
            "Unauthorized temporal injection entered"
        )


print("PASS: real-observation CUDA batch prepared")
print("PASS: untrusted temporal claims constructed")
print("PASS: no authenticated session injected")


section("10. TEST CUDA ADAPTER AUTHORIZATION ISOLATION")

with patch.object(
    projection,
    "register_forward_hook",
    side_effect=AssertionError(
        "Unauthorized hook registration attempted"
    ),
) as hook_spy:

    reject_adapter(
        "central authorization denied",
        lambda:
            AdapterAuthorizationBoundary
            .require_authorized_injection(
                entrypoint="historical_direct",
                state_projection=projection,
                adapter=adapter,
                reasoning_ids=reasoning_ids,
            ),
    )

    reject_adapter(
        "historical direct adapter denied",
        direct_request,
    )

    reject_adapter(
        "zero reasoning IDs denied",
        lambda: direct_request(
            torch.zeros_like(reasoning_ids)
        ),
    )

    reject_adapter(
        "nonzero reasoning IDs denied",
        lambda: direct_request(
            torch.ones_like(reasoning_ids)
        ),
    )

    reject_adapter(
        "inference guard without IDs denied",
        inference_request,
    )

    reject_adapter(
        "inference guard with IDs denied",
        lambda: inference_request(ids=reasoning_ids),
    )

    reject_adapter(
        "temporal guard without IDs denied",
        temporal_request,
    )

    reject_adapter(
        "temporal guard with IDs denied",
        lambda: temporal_request(ids=reasoning_ids),
    )

    replaced_instruction_batch = {
        **batch,
        "task": ["unauthorized replacement instruction"],
    }

    reject_adapter(
        "substituted instruction inference denied",
        lambda: inference_request(
            candidate_batch=replaced_instruction_batch
        ),
    )

    substituted_instruction_stamps = (
        TemporalProvenanceBoundary.make_untrusted_claims(
            replaced_instruction_batch,
            episode_id=local_claim.episode_id,
            timestep=local_claim.timestep,
        )
    )

    reject_adapter(
        "self-attested instruction substitution denied",
        lambda: temporal_request(
            candidate_batch=replaced_instruction_batch,
            candidate_stamps=substituted_instruction_stamps,
        ),
    )

    modified_observation_batch = {
        **batch,
        "observation.state": torch.ones_like(state),
    }

    reject_adapter(
        "modified observation inference denied",
        lambda: inference_request(
            candidate_batch=modified_observation_batch
        ),
    )

    modified_observation_stamps = (
        TemporalProvenanceBoundary.make_untrusted_claims(
            modified_observation_batch,
            episode_id=local_claim.episode_id,
            timestep=local_claim.timestep,
        )
    )

    reject_adapter(
        "self-attested observation substitution denied",
        lambda: temporal_request(
            candidate_batch=modified_observation_batch,
            candidate_stamps=modified_observation_stamps,
        ),
    )

    contaminated_batch = {
        **batch,
        "gold_reasoning": torch.zeros(
            1, 5, device=device
        ),
    }

    reject_adapter(
        "gold reasoning inference payload denied",
        lambda: inference_request(
            candidate_batch=contaminated_batch,
        ),
    )

    reject_adapter(
        "gold reasoning temporal payload denied",
        lambda: temporal_request(
            candidate_batch=contaminated_batch,
        ),
    )

    forged_session_batch = {
        **batch,
        "session_id": "self_attested_session",
        "nonce": "self_attested_nonce",
    }

    reject_adapter(
        "self-attested session inference denied",
        lambda: inference_request(
            candidate_batch=forged_session_batch,
        ),
    )

    reject_adapter(
        "self-attested session temporal denied",
        lambda: temporal_request(
            candidate_batch=forged_session_batch,
        ),
    )

    section("11. VERIFY INDEPENDENT DENIAL FALLBACKS")

    with patch.object(
        AdapterAuthorizationBoundary,
        "require_authorized_injection",
        return_value=None,
    ):
        reject_adapter(
            "historical direct fallback denied",
            direct_request,
        )

        reject_adapter(
            "inference guard fallback denied",
            inference_request,
        )

        reject_adapter(
            "temporal guard fallback denied",
            temporal_request,
        )

    require(
        hook_spy.call_count == 0,
        "Tested interface attempted hook registration",
    )

    print("PASS: zero tested hook-registration attempts")


section("12. VERIFY TEST COUNTS")

require(
    len(adapter_test_names) == 19,
    "Expected 19 adapter negative tests; found "
    + str(len(adapter_test_names)),
)

require(
    len(adapter_test_names) ==
    len(set(adapter_test_names)),
    "Duplicate adapter test identities",
)

total_negative = (
    len(acquisition_test_names)
    + len(adapter_test_names)
)

require(
    total_negative == 74,
    "Expected 74 total negative tests",
)

print("PASS: acquisition negative tests: 55")
print("PASS: CUDA adapter negative tests: 19")
print("PASS: independent fallback tests: 3 (included)")
print("PASS: total Block 3 negative tests: 74")


section("13. VERIFY CUDA PARAMETER AND OUTPUT INTEGRITY")

with torch.inference_mode():
    output_after = projection(state).detach().clone()

torch.cuda.synchronize()

require(
    torch.equal(output_before, output_after),
    "Projection output changed",
)

require(
    len(projection._forward_hooks) == hooks_before,
    "Projection hook count changed",
)

for before, current in zip(
    projection_before,
    projection.parameters(),
):
    require(
        torch.equal(before, current.detach()),
        "Projection parameter changed",
    )

for before, current in zip(
    adapter_before,
    adapter.parameters(),
):
    require(
        torch.equal(before, current.detach()),
        "Adapter parameter changed",
    )

require(
    all(
        p.grad is None for p in projection.parameters()
    ),
    "Unexpected projection gradients",
)

require(
    all(
        p.grad is None for p in adapter.parameters()
    ),
    "Unexpected adapter gradients",
)

print("PASS: CUDA projection output unchanged")
print("PASS: CUDA projection parameters unchanged")
print("PASS: CUDA adapter parameters unchanged")
print("PASS: no unexpected forward hooks")
print("PASS: no unexpected parameter gradients")


section("14. PRESERVE RESEARCH GATE RESTRICTIONS")

require(
    decision.runtime_instruction_authenticated is False,
    "Runtime instruction improperly authenticated",
)
require(
    decision.trusted_replay_protection_verified is False,
    "Trusted replay protection improperly claimed",
)
require(
    decision.external_issuer_authenticated is False,
    "External issuer improperly authenticated",
)
require(
    decision.adapter_conditioning_authorized is False,
    "Adapter conditioning improperly authorized",
)

print("External issuer authenticity: UNVERIFIED")
print("Independent trust anchor: UNVERIFIED")
print("Trusted session binding: UNVERIFIED")
print("Trusted freshness: UNVERIFIED")
print("Trusted replay protection: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Full SmolVLA integration: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer created: NO")
print("Optimizer steps: ZERO")
print("Learned training: NOT PERFORMED")


section("15. SAVE BLOCK 3 RESEARCH EVIDENCE")

report = {
    "research_day": 32,
    "block": 3,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "CUDA_ACQUISITION_BOUNDARY_TESTS_PASSED",

    "source_kind": "descriptor_bound_local_libero_hdf5",
    "source_episode": local_claim.episode_id,
    "source_timestep": local_claim.timestep,
    "instruction_sha256": local_claim.instruction_sha256,
    "observation_sha256": local_claim.observation_sha256,
    "local_binding_sha256": local_claim.local_binding_sha256,
    "policy_tensor_sha256": tensor_bundle.tensor_sha256,

    "gpu_details": gpu,
    "compute_device": "cuda",
    "real_libero_train_observations_used": True,
    "fresh_hdf5_tensor_continuity_verified": True,
    "cuda_tensor_transfer_values_preserved": True,
    "local_instruction_consistency_verified": True,
    "local_observation_consistency_verified": True,
    "diagnostic_only_acquisition_contract": True,

    "acquisition_negative_tests_passed":
        len(acquisition_test_names),
    "acquisition_negative_test_names":
        acquisition_test_names,
    "cuda_adapter_negative_tests_passed":
        len(adapter_test_names),
    "cuda_adapter_negative_test_names":
        adapter_test_names,
    "total_negative_tests_passed": total_negative,
    "independent_fallback_tests_included": 3,

    "reviewed_adapter_interfaces": [
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    ],
    "tested_forward_hook_registration_attempts": 0,
    "tested_projection_output_unchanged": True,
    "tested_projection_parameters_unchanged": True,
    "tested_adapter_parameters_unchanged": True,
    "unexpected_forward_hooks": 0,
    "parameter_gradients_absent": True,

    "actual_cryptographic_verification_performed": False,
    "persistent_replay_cache_tested": False,
    "external_issuer_authenticated": False,
    "independent_trust_anchor_verified": False,
    "trusted_session_binding_verified": False,
    "trusted_freshness_verified": False,
    "trusted_replay_protection_verified": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_enforcement_verified": False,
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

with (ROOT / REPORT).open(
    "x",
    encoding="utf-8",
) as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")

require(
    git_status() == {
        "?? " + SCRIPT,
        "?? " + REPORT,
    },
    "Unexpected repository changes after experiment",
)

print("PASS: structured Block 3 evidence saved")
print("PASS: exactly two new experimental artifacts")
print("PASS: no unrelated repository modifications")


section("DAY 32 BLOCK 3 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: TESTED; GIT CLOSURE PENDING")
print("Block 4: PENDING")
print("Acquisition negative tests:", len(acquisition_test_names))
print("CUDA adapter negative tests:", len(adapter_test_names))
print("Total negative tests:", total_negative)
print("Tested hook-registration attempts: ZERO")
print("Trusted replay protection: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 32 BLOCK 3 CUDA VERIFICATION COMPLETE")
