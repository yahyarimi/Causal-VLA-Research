"""Day 33 Block 3 — CUDA reasoning and SmolVLA feasibility.

Research questions:
1. Do real LIBERO observation tensors retain their values on CUDA?
2. Are synthetic reasoning-ID prototypes shape-compatible with
   the existing frozen reasoning adapter and state projection?
3. Do the reviewed inference boundaries reject unauthorized inputs?
4. What SmolVLA interface evidence exists in the installed
   LeRobot package without loading a checkpoint?

No genuine reasoning generation, full SmolVLA inference,
adapter injection, optimizer creation, or training.
"""

from pathlib import Path
from dataclasses import replace
from datetime import datetime
from unittest.mock import patch
import ast
import hashlib
import importlib.metadata
import json
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASELINE = "664d6e4"

SCRIPT = (
    "experiments/day33/"
    "03_verify_cuda_reasoning_feasibility.py"
)
EVIDENCE = (
    "outputs/day33/"
    "03_cuda_reasoning_feasibility.json"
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
        "Missing research evidence: " + relative,
    )

    return json.loads(path.read_text(encoding="utf-8"))


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 33 BLOCK 3 — CUDA REASONING FEASIBILITY")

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
    git_status() == {"?? " + SCRIPT},
    "Unexpected working-tree changes: "
    + repr(sorted(git_status())),
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

require(
    not (ROOT / EVIDENCE).exists(),
    "Refusing to overwrite CUDA research evidence",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Block 2 closing commit verified")
print("PASS: repository synchronized")
print("PASS: exact initial artifact scope")
print("PASS: no unrelated modifications")


section("1. VERIFY DAY 33 BLOCKS 1 AND 2")

b1 = read_json(
    "outputs/day33/01_non_oracle_inference_audit.json"
)

b2 = read_json(
    "outputs/day33/02_non_oracle_reasoning_source.json"
)

day32 = read_json(
    "outputs/day32/04_final_gate_review.json"
)

day32_cuda = read_json(
    "outputs/day32/03_cuda_instruction_acquisition.json"
)

day31_source = read_json(
    "outputs/day31/01_instruction_acquisition_audit.json"
)

require(
    b1["status"] ==
    "NON_ORACLE_INFERENCE_SOURCE_AUDIT_PASSED",
    "Day 33 Block 1 incomplete",
)

require(
    b2["status"] ==
    "NON_ORACLE_REASONING_SOURCE_CONTRACT_TESTS_PASSED",
    "Day 33 Block 2 incomplete",
)

require(
    b1["baseline_commit"] == "907477c",
    "Incorrect Block 1 baseline",
)

require(
    b2["baseline_commit"] == "7a44601",
    "Incorrect Block 2 baseline",
)

require(
    b1["tracked_python_files_inspected"] == 237,
    "Source-audit inventory mismatch",
)

require(
    b2["source_negative_tests_passed"] == 79,
    "Block 2 reasoning-source test count mismatch",
)

require(
    b2["adapter_regression_tests_passed"] == 4,
    "Block 2 adapter regression count mismatch",
)

require(
    b2["total_negative_tests_passed"] == 83,
    "Block 2 total test count mismatch",
)

require(
    day32["status"] == "DAY32_EVIDENCE_REVIEW_PASSED",
    "Day 32 baseline evidence incomplete",
)

for record in (b1, b2, day32):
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

print("PASS: Block 1 source audit verified")
print("PASS: Block 2 reasoning-source contract verified")
print("PASS: previous 83 negative tests recorded")
print("PASS: Day 32 CUDA evidence available")
print("PASS: G5/G6/G7 remain UNVERIFIED")


section("2. VERIFY CUDA ENVIRONMENT")

require(
    torch.cuda.is_available(),
    "CUDA unavailable: cannot run CUDA research experiment",
)

torch.cuda.set_device(0)
torch.set_num_threads(2)

device = torch.device("cuda:0")

free_bytes, total_bytes = torch.cuda.mem_get_info()

require(
    free_bytes >= 256 * 1048576,
    "Insufficient free CUDA memory",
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


section("3. INSPECT INSTALLED SMOLVLA INTERFACES OFFLINE")

# This inspects installed distribution files only.
# It does not import SmolVLAPolicy, instantiate a model,
# download a checkpoint or execute a policy forward pass.

package_versions = {}

for package in ("torch", "transformers", "lerobot"):
    try:
        package_versions[package] = (
            importlib.metadata.version(package)
        )
    except importlib.metadata.PackageNotFoundError:
        package_versions[package] = None

    print(package + ":", package_versions[package])

require(
    package_versions["lerobot"] is not None,
    "LeRobot distribution metadata unavailable",
)

distribution = importlib.metadata.distribution("lerobot")

distribution_files = list(distribution.files or [])

smolvla_candidates = sorted(
    str(file)
    for file in distribution_files
    if "smolvla" in str(file).lower()
    and str(file).endswith(".py")
)

smolvla_inspection = []

for relative in smolvla_candidates[:16]:
    installed_path = Path(
        distribution.locate_file(relative)
    )

    item = {
        "distribution_file": relative,
        "source_available": False,
        "parse_success": False,
        "classes": [],
    }

    if installed_path.is_file():
        item["source_available"] = True

        try:
            code = installed_path.read_text(
                encoding="utf-8"
            )
            tree = ast.parse(code)

            item["parse_success"] = True

            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    if "smolvla" in node.name.lower():
                        methods = [
                            child.name
                            for child in node.body
                            if isinstance(
                                child,
                                (
                                    ast.FunctionDef,
                                    ast.AsyncFunctionDef,
                                ),
                            )
                        ]

                        item["classes"].append({
                            "name": node.name,
                            "methods": methods,
                        })

        except (OSError, UnicodeError, SyntaxError) as error:
            item["inspection_error"] = (
                type(error).__name__
            )

    smolvla_inspection.append(item)

print(
    "SmolVLA-related Python files in package metadata:",
    len(smolvla_candidates),
)

for item in smolvla_inspection:
    print("\nPACKAGE FILE:", item["distribution_file"])
    print("  Source available:", item["source_available"])
    print("  AST parses:", item["parse_success"])

    for klass in item["classes"]:
        print("  Class:", klass["name"])
        print(
            "  Relevant methods:",
            [
                name for name in klass["methods"]
                if name in (
                    "forward",
                    "select_action",
                    "predict_action_chunk",
                    "from_pretrained",
                )
            ],
        )

print()
print(
    "NOTE: installed interfaces are static feasibility "
    "evidence, not successful checkpoint loading or inference."
)


section("4. REOPEN REAL LIBERO OBSERVATION")

from src.reasoning.bound_instruction_contract import (
    read_local_observation_instruction,
)

from src.reasoning.bound_instruction_tensor_boundary import (
    build_instruction_tensor_audit,
    verify_instruction_tensor_audit,
)

from src.reasoning.non_oracle_reasoning_source import (
    build_local_diagnostic_reasoning_claim,
    audit_local_diagnostic_reasoning_source,
    require_non_oracle_reasoning_source,
    require_reasoning_conditioning_from_source,
)

record = read_local_observation_instruction(
    day31_source["source_task_file"],
    day31_source["source_episode"],
    day31_source["source_timestep"],
)

claim = build_local_diagnostic_reasoning_claim(record)

decision = audit_local_diagnostic_reasoning_source(
    record,
    claim,
)

require(
    claim.episode_id == "demo_0",
    "Unexpected LIBERO episode",
)

require(
    claim.timestep == 19,
    "Unexpected LIBERO timestep",
)

for field in (
    "instruction_sha256",
    "observation_sha256",
    "local_binding_sha256",
):
    require(
        getattr(claim, field) ==
        b2[field] == day32_cuda[field],
        "Source fingerprint mismatch: " + field,
    )

for field in (
    "local_instruction_consistent",
    "local_observation_consistent",
    "local_episode_timestep_consistent",
    "local_binding_consistent",
):
    require(
        getattr(decision, field) is True,
        "Local source consistency incomplete: " + field,
    )

for field in (
    "live_causal_availability_verified",
    "runtime_instruction_authenticated",
    "non_oracle_generator_verified",
    "oracle_free_runtime_dataflow_verified",
    "generated_reasoning_verified",
    "adapter_conditioning_authorized",
):
    require(
        getattr(decision, field) is False,
        "Unsupported research claim: " + field,
    )

print("PASS: LIBERO-Spatial TRAIN sample reopened")
print("Episode:", claim.episode_id)
print("Timestep:", claim.timestep)
print("PASS: instruction fingerprint continuity")
print("PASS: observation fingerprint continuity")
print("PASS: local binding fingerprint continuity")
print("PASS: no runtime or generator trust promoted")


section("5. VERIFY REAL OBSERVATION TENSOR CONTINUITY")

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
    "Tensor path incorrectly authenticated instruction",
)

require(
    tensor_result["adapter_conditioning_authorized"]
    is False,
    "Tensor path incorrectly authorized adapter",
)

require(
    tensor_bundle.tensor_sha256 ==
    day32_cuda["policy_tensor_sha256"],
    "Policy tensor fingerprint mismatch",
)

required_observations = {
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
}

require(
    set(tensor_bundle.observations) ==
    required_observations,
    "Unexpected observation tensor keys",
)

cuda_observations = {
    name: tensor.detach().to(device)
    for name, tensor in
    tensor_bundle.observations.items()
}

for name, cpu_tensor in tensor_bundle.observations.items():
    gpu_tensor = cuda_observations[name]

    require(
        gpu_tensor.device.type == "cuda",
        "Observation not transferred to CUDA: " + name,
    )

    require(
        torch.equal(
            cpu_tensor.detach().cpu(),
            gpu_tensor.detach().cpu(),
        ),
        "CUDA tensor differs from source: " + name,
    )

state = cuda_observations["observation.state"]

require(
    tuple(state.shape) == (1, 8),
    "Expected robot state shape [1, 8]",
)

for name in (
    "observation.images.image",
    "observation.images.image2",
):
    tensor = cuda_observations[name]

    require(
        tensor.ndim == 4
        and tensor.shape[0] == 1
        and tensor.shape[1] == 3,
        "Invalid image shape: " + name,
    )

print("PASS: real LIBERO observation tensor continuity")
print("PASS: fresh HDF5 reread continuity")
print("PASS: policy tensor SHA-256 continuity")
print("PASS: two camera tensors transferred to CUDA")
print("PASS: robot proprioceptive state transferred")
print("PASS: CPU and CUDA tensor values agree")


section("6. TEST ISOLATED REASONING TENSOR SHAPES")

from src.reasoning.learned_state_adapter import (
    ReasoningStateAdapter,
    inject_reasoning_at_state_projection,
)

torch.manual_seed(3303)

hidden_size = 960
vocab_sizes = (5, 4, 5, 6, 5)

projection = torch.nn.Linear(
    8,
    hidden_size,
).to(device)

adapter = ReasoningStateAdapter(
    vocab_sizes=vocab_sizes,
    hidden_size=hidden_size,
).to(device)

projection.eval().requires_grad_(False)
adapter.eval().requires_grad_(False)

# SYNTHETIC shape probe only:
# These IDs are not predicted reasoning and are never
# supplied to an authorized policy-inference pathway.
probe_ids = torch.zeros(
    1,
    5,
    dtype=torch.long,
    device=device,
)

require(
    probe_ids.shape == (1, 5),
    "Reasoning-ID shape mismatch",
)

require(
    probe_ids.dtype == torch.long,
    "Reasoning-ID dtype mismatch",
)

require(
    probe_ids.device.type == "cuda",
    "Reasoning IDs not on CUDA",
)

projection_before = [
    p.detach().clone()
    for p in projection.parameters()
]

adapter_before = [
    p.detach().clone()
    for p in adapter.parameters()
]

hooks_before = len(projection._forward_hooks)

with torch.inference_mode():
    projected_state = projection(state)
    adapter_probe = adapter(probe_ids)

torch.cuda.synchronize()

require(
    isinstance(adapter_probe, torch.Tensor),
    "Adapter shape probe did not return a tensor",
)

require(
    tuple(projected_state.shape) == (1, hidden_size),
    "Unexpected projection output shape",
)

require(
    tuple(adapter_probe.shape) == (1, hidden_size),
    "Unexpected adapter probe output shape",
)

require(
    projected_state.device.type == "cuda"
    and adapter_probe.device.type == "cuda",
    "Model-shaped tensors not on CUDA",
)

require(
    torch.isfinite(projected_state).all().item(),
    "Projection produced non-finite values",
)

require(
    torch.isfinite(adapter_probe).all().item(),
    "Adapter probe produced non-finite values",
)

with torch.inference_mode():
    output_before = projection(state).detach().clone()

print("PASS: real state projection shape [1, 960]")
print("PASS: synthetic reasoning-ID shape [1, 5]")
print("PASS: synthetic reasoning-ID dtype torch.long")
print("PASS: isolated adapter output shape [1, 960]")
print("PASS: isolated CUDA tensors are finite")
print("PASS: no policy conditioning performed")
print(
    "NOTE: synthetic IDs verify tensor compatibility "
    "only; they are not inference-time predictions."
)


section("7. RECHECK SOURCE LEAKAGE REJECTIONS")

source_test_names = []


def reject_source(name, operation):
    try:
        operation()
    except (PermissionError, ValueError, TypeError) as error:
        require(
            bool(str(error)),
            "Rejection lacked explanation: " + name,
        )
    else:
        raise AssertionError(
            "Unsafe reasoning source accepted: " + name
        )

    source_test_names.append(name)
    print("PASS:", name)


content_fields = (
    "generator_output",
    "external_reasoning_ids",
    "offline_gold_reasoning",
    "expert_actions",
    "future_observations",
    "future_actions",
    "success_feedback",
    "evaluation_metrics",
    "prior_history",
    "external_task_instruction",
    "claimed_generator_name",
    "claimed_checkpoint_path",
    "claimed_input_timestamp",
    "claimed_authenticated_session",
    "claimed_issuer_signature",
    "model_reasoning_logits",
)

for field in content_fields:
    for label, value in (
        ("nonempty", "untrusted_payload"),
        ("empty", ""),
    ):
        changed = replace(
            claim,
            **{field: value},
        )

        reject_source(
            f"{field} {label} rejected",
            lambda changed=changed:
                audit_local_diagnostic_reasoning_source(
                    record, changed
                ),
        )


assertion_fields = (
    "asserted_non_oracle_generator",
    "asserted_causally_available",
    "asserted_runtime_authenticated",
    "asserted_oracle_free",
    "asserted_adapter_authorized",
)

for field in assertion_fields:
    for value in (True, 1, "true"):
        changed = replace(
            claim,
            **{field: value},
        )

        reject_source(
            f"{field}={value!r} rejected",
            lambda changed=changed:
                audit_local_diagnostic_reasoning_source(
                    record, changed
                ),
        )


direct_mutations = (
    ("caller-selected reasoning origin",
     {"origin_kind": "caller_supplied_reasoning"}),
    ("claimed live policy origin",
     {"origin_kind": "live_policy_inference"}),
    ("claimed trained model origin",
     {"origin_kind": "trained_reasoning_generator"}),
    ("empty source classification",
     {"origin_kind": ""}),
    ("other episode identity",
     {"episode_id": "demo_999"}),
    ("empty episode identity",
     {"episode_id": ""}),
    ("stale timestep",
     {"timestep": claim.timestep - 1}),
    ("future timestep",
     {"timestep": claim.timestep + 1}),
    ("boolean timestep",
     {"timestep": True}),
    ("modified instruction fingerprint",
     {"instruction_sha256": "0" * 64}),
    ("modified observation fingerprint",
     {"observation_sha256": "0" * 64}),
    ("modified local binding",
     {"local_binding_sha256": "0" * 64}),
    ("missing camera observation field",
     {"observation_fields": (
         "observation.images.image",
         "observation.state",
     )}),
    ("additional unverified field",
     {"observation_fields":
      claim.observation_fields + ("future_state",)}),
    ("reordered observation fields",
     {"observation_fields":
      tuple(reversed(claim.observation_fields))}),
    ("list-based observation field declaration",
     {"observation_fields":
      list(claim.observation_fields)}),
)

for name, updates in direct_mutations:
    changed = replace(claim, **updates)

    reject_source(
        name + " rejected",
        lambda changed=changed:
            audit_local_diagnostic_reasoning_source(
                record, changed
            ),
    )


acquisition_mutations = (
    ("caller-supplied instruction issuer",
     {"issuer_id": "self_declared"}),
    ("caller-supplied runtime session",
     {"session_id": "self_session"}),
    ("caller-supplied verification key",
     {"issuer_public_key": "forged_key"}),
    ("caller-supplied signature",
     {"signature": "forged_signature"}),
    ("caller-supplied replay nonce",
     {"nonce": "self_nonce"}),
    ("caller-asserted runtime authentication",
     {"asserted_runtime_authenticated": True}),
    ("caller-asserted freshness",
     {"asserted_fresh": True}),
    ("caller-asserted replay protection",
     {"asserted_replay_free": True}),
    ("offline reasoning contamination",
     {"offline_gold_reasoning": [0, 0, 0, 0, 0]}),
)

for name, updates in acquisition_mutations:
    changed_acquisition = replace(
        claim.acquisition_claim,
        **updates,
    )

    changed = replace(
        claim,
        acquisition_claim=changed_acquisition,
    )

    reject_source(
        name + " rejected",
        lambda changed=changed:
            audit_local_diagnostic_reasoning_source(
                record, changed
            ),
    )


modified_local = replace(
    claim.acquisition_claim.local_claim,
    instruction="unauthorized replacement instruction",
)

modified_acquisition = replace(
    claim.acquisition_claim,
    local_claim=modified_local,
)

additional_cases = (
    (
        "embedded instruction replacement rejected",
        lambda: audit_local_diagnostic_reasoning_source(
            record,
            replace(
                claim,
                acquisition_claim=modified_acquisition,
            ),
        ),
    ),
    (
        "dictionary reasoning claim rejected",
        lambda: audit_local_diagnostic_reasoning_source(
            record, dict(claim.__dict__)
        ),
    ),
    (
        "invalid acquisition claim rejected",
        lambda: audit_local_diagnostic_reasoning_source(
            record, replace(claim, acquisition_claim={})
        ),
    ),
    (
        "invalid source record rejected",
        lambda: audit_local_diagnostic_reasoning_source(
            {}, claim
        ),
    ),
    (
        "invalid diagnostic claim construction rejected",
        lambda: build_local_diagnostic_reasoning_claim({}),
    ),
    (
        "valid local claim cannot verify non-oracle generation",
        lambda: require_non_oracle_reasoning_source(
            record, claim
        ),
    ),
    (
        "valid local claim cannot authorize conditioning",
        lambda: require_reasoning_conditioning_from_source(
            record, claim
        ),
    ),
)

for name, operation in additional_cases:
    reject_source(name, operation)

require(
    len(source_test_names) == 79,
    "Expected 79 source negative tests",
)

require(
    len(set(source_test_names)) == 79,
    "Duplicate source negative-test identities",
)

require(
    set(source_test_names) ==
    set(b2["source_negative_test_names"]),
    "Source rejection cases differ from Block 2",
)

print("PASS: 79 source rejection cases")
print("PASS: source rejection inventory agrees with Block 2")
print("PASS: no oracle input promoted to generator output")
print("PASS: valid local evidence cannot authorize conditioning")


section("8. PREPARE UNTRUSTED CUDA INFERENCE BATCH")

from src.reasoning.adapter_authorization import (
    AdapterAuthorizationBoundary,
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

batch = {
    **cuda_observations,
    "task": [
        claim.acquisition_claim.local_claim.instruction
    ],
}

stamps = TemporalProvenanceBoundary.make_untrusted_claims(
    batch,
    episode_id=claim.episode_id,
    timestep=claim.timestep,
)

adapter_test_names = []


def reject_adapter(name, operation):
    previous_hook_count = len(projection._forward_hooks)

    try:
        operation()
    except (PermissionError, ValueError, TypeError) as error:
        require(
            bool(str(error)),
            "Adapter rejection lacked explanation: " + name,
        )
    else:
        raise AssertionError(
            "Unauthorized adapter operation accepted: " + name
        )

    require(
        len(projection._forward_hooks) ==
        previous_hook_count,
        "Adapter operation changed hook count: " + name,
    )

    adapter_test_names.append(name)
    print("PASS:", name)


def direct_request(ids=probe_ids):
    with inject_reasoning_at_state_projection(
        projection, adapter, ids
    ):
        raise AssertionError(
            "Unauthorized direct adapter injection entered"
        )


def inference_request(candidate_batch=None, ids=None):
    selected_batch = (
        batch if candidate_batch is None else candidate_batch
    )

    with guarded_inference_adapter_injection(
        projection,
        adapter,
        selected_batch,
        reasoning_ids=ids,
    ):
        raise AssertionError(
            "Unauthorized inference adapter entered"
        )


def temporal_request(
    candidate_batch=None,
    candidate_stamps=None,
    ids=None,
):
    selected_batch = (
        batch if candidate_batch is None else candidate_batch
    )

    selected_stamps = (
        stamps if candidate_stamps is None else candidate_stamps
    )

    with guarded_temporal_adapter_injection(
        projection,
        adapter,
        selected_batch,
        selected_stamps,
        claimed_episode_id=claim.episode_id,
        claimed_timestep=claim.timestep,
        reasoning_ids=ids,
    ):
        raise AssertionError(
            "Unauthorized temporal adapter entered"
        )


section("9. TEST CUDA ADAPTER AUTHORIZATION")

with patch.object(
    projection,
    "register_forward_hook",
    side_effect=AssertionError(
        "Unauthorized forward-hook registration attempted"
    ),
) as hook_spy:

    reject_adapter(
        "central adapter authorization denied",
        lambda:
            AdapterAuthorizationBoundary
            .require_authorized_injection(
                entrypoint="historical_direct",
                state_projection=projection,
                adapter=adapter,
                reasoning_ids=probe_ids,
            ),
    )

    reject_adapter(
        "historical direct adapter denied",
        direct_request,
    )

    reject_adapter(
        "synthetic zero reasoning IDs denied",
        lambda: direct_request(
            torch.zeros_like(probe_ids)
        ),
    )

    reject_adapter(
        "synthetic nonzero reasoning IDs denied",
        lambda: direct_request(
            torch.ones_like(probe_ids)
        ),
    )

    reject_adapter(
        "inference without reasoning IDs denied",
        inference_request,
    )

    reject_adapter(
        "inference with synthetic IDs denied",
        lambda: inference_request(ids=probe_ids),
    )

    reject_adapter(
        "temporal without reasoning IDs denied",
        temporal_request,
    )

    reject_adapter(
        "temporal with synthetic IDs denied",
        lambda: temporal_request(ids=probe_ids),
    )

    substituted_batch = {
        **batch,
        "task": ["unauthorized substituted task"],
    }

    reject_adapter(
        "substituted instruction inference denied",
        lambda: inference_request(
            candidate_batch=substituted_batch
        ),
    )

    substituted_stamps = (
        TemporalProvenanceBoundary.make_untrusted_claims(
            substituted_batch,
            episode_id=claim.episode_id,
            timestep=claim.timestep,
        )
    )

    reject_adapter(
        "self-attested instruction substitution denied",
        lambda: temporal_request(
            candidate_batch=substituted_batch,
            candidate_stamps=substituted_stamps,
        ),
    )

    changed_state_batch = {
        **batch,
        "observation.state": torch.ones_like(state),
    }

    reject_adapter(
        "modified state inference denied",
        lambda: inference_request(
            candidate_batch=changed_state_batch
        ),
    )

    changed_state_stamps = (
        TemporalProvenanceBoundary.make_untrusted_claims(
            changed_state_batch,
            episode_id=claim.episode_id,
            timestep=claim.timestep,
        )
    )

    reject_adapter(
        "self-attested state modification denied",
        lambda: temporal_request(
            candidate_batch=changed_state_batch,
            candidate_stamps=changed_state_stamps,
        ),
    )

    contaminated_batch = {
        **batch,
        "gold_reasoning": torch.zeros(
            1, 5, device=device
        ),
    }

    reject_adapter(
        "offline gold reasoning inference denied",
        lambda: inference_request(
            candidate_batch=contaminated_batch,
        ),
    )

    reject_adapter(
        "offline gold reasoning temporal denied",
        lambda: temporal_request(
            candidate_batch=contaminated_batch,
        ),
    )

    untrusted_session_batch = {
        **batch,
        "session_id": "self_attested_session",
        "nonce": "self_attested_nonce",
    }

    reject_adapter(
        "self-attested session inference denied",
        lambda: inference_request(
            candidate_batch=untrusted_session_batch,
        ),
    )

    reject_adapter(
        "self-attested session temporal denied",
        lambda: temporal_request(
            candidate_batch=untrusted_session_batch,
        ),
    )

    section("10. VERIFY INDEPENDENT DENIAL FALLBACKS")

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
        "Reviewed interface attempted hook registration",
    )

print("PASS: zero tested forward-hook registration attempts")


section("11. VERIFY NEGATIVE TEST TOTALS")

require(
    len(adapter_test_names) == 19,
    "Expected 19 CUDA adapter negative tests",
)

require(
    len(set(adapter_test_names)) == 19,
    "Duplicate adapter test identities",
)

total_negative = (
    len(source_test_names)
    + len(adapter_test_names)
)

require(
    total_negative == 98,
    "Expected 98 total Block 3 negative tests",
)

print("PASS: reasoning-source rejection tests: 79")
print("PASS: CUDA adapter negative tests: 19")
print("PASS: fallback tests included in the 19: 3")
print("PASS: Block 3 negative tests: 98")

print(
    "NOTE: source rejection cases run during a "
    "CUDA-enabled experiment but validate Python "
    "claim logic, not GPU-specific authentication."
)


section("12. VERIFY PARAMETER AND OUTPUT INTEGRITY")

with torch.inference_mode():
    output_after = projection(state).detach().clone()

torch.cuda.synchronize()

require(
    torch.equal(output_before, output_after),
    "CUDA state projection output changed",
)

require(
    len(projection._forward_hooks) == hooks_before,
    "Unexpected forward hooks",
)

for before, current in zip(
    projection_before,
    projection.parameters(),
):
    require(
        torch.equal(before, current.detach()),
        "Projection parameters changed",
    )

for before, current in zip(
    adapter_before,
    adapter.parameters(),
):
    require(
        torch.equal(before, current.detach()),
        "Adapter parameters changed",
    )

require(
    all(p.grad is None for p in projection.parameters()),
    "Unexpected projection gradients",
)

require(
    all(p.grad is None for p in adapter.parameters()),
    "Unexpected adapter gradients",
)

print("PASS: projection output unchanged")
print("PASS: projection parameters unchanged")
print("PASS: adapter parameters unchanged")
print("PASS: no unexpected forward hooks")
print("PASS: no unexpected parameter gradients")


section("13. RECORD REAL INFERENCE LIMITATIONS")

limitations = {
    "non_oracle_reasoning_generator_verified": False,
    "generated_reasoning_verified": False,
    "live_causal_availability_verified": False,
    "oracle_free_runtime_dataflow_verified": False,
    "runtime_instruction_authenticated": False,
    "full_smolvla_integration_verified": False,
    "global_adapter_enforcement_verified": False,
    "adapter_conditioning_authorized": False,
    "smolvla_checkpoint_loaded": False,
    "full_smolvla_forward_executed": False,
    "policy_actions_generated": False,
    "reasoning_predictions_generated": False,
    "optimizer_created": False,
    "training_performed": False,
    "training_readiness": False,
}

require(
    all(value is False for value in limitations.values()),
    "An unsupported research success flag was set",
)

print("Non-oracle generator: UNVERIFIED")
print("Live causal input availability: UNVERIFIED")
print("Oracle-free runtime inference: UNVERIFIED")
print("Trusted task instruction: UNVERIFIED")
print("Full SmolVLA inference: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Optimizer steps: ZERO")
print("Training readiness: FALSE")
print("Learned training: NOT PERFORMED")


section("14. SAVE STRUCTURED CUDA RESEARCH EVIDENCE")

report = {
    "research_day": 33,
    "block": 3,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "CUDA_REASONING_FEASIBILITY_TESTS_PASSED",

    "source_kind":
        "descriptor_bound_local_libero_hdf5_diagnostic",
    "source_episode": claim.episode_id,
    "source_timestep": claim.timestep,
    "instruction_sha256": claim.instruction_sha256,
    "observation_sha256": claim.observation_sha256,
    "local_binding_sha256": claim.local_binding_sha256,
    "policy_tensor_sha256": tensor_bundle.tensor_sha256,

    "compute_device": "cuda",
    "gpu_details": gpu,
    "package_versions": package_versions,
    "installed_smolvla_python_files":
        smolvla_candidates,
    "smolvla_static_interface_inspection":
        smolvla_inspection,
    "installed_interface_inventory_only": True,

    "real_libero_train_observations_used": True,
    "fresh_hdf5_tensor_continuity_verified": True,
    "cuda_transfer_values_preserved": True,
    "local_instruction_consistency_verified": True,
    "local_observation_consistency_verified": True,

    "synthetic_reasoning_ids_used_for_shape_probe": True,
    "synthetic_reasoning_ids_are_predictions": False,
    "reasoning_ids_shape": list(probe_ids.shape),
    "reasoning_ids_dtype": str(probe_ids.dtype),
    "adapter_probe_shape": list(adapter_probe.shape),
    "projection_output_shape": list(projected_state.shape),
    "isolated_adapter_shape_compatibility_verified": True,
    "adapter_probe_is_full_smolvla_inference": False,

    "source_negative_tests_passed": len(source_test_names),
    "source_negative_test_names": source_test_names,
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

    **limitations,

    "full_smolvla_loaded": False,
    "optimizer_steps": 0,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
}

with (ROOT / EVIDENCE).open(
    "x",
    encoding="utf-8",
) as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")

require(
    git_status() == {
        "?? " + SCRIPT,
        "?? " + EVIDENCE,
    },
    "Unexpected repository changes after experiment",
)

print("PASS: Block 3 CUDA research evidence saved")
print("PASS: exactly two experimental artifacts")
print("PASS: no unrelated repository modifications")


section("DAY 33 BLOCK 3 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: TESTED; GIT CLOSURE PENDING")
print("Block 4: PENDING")

print("Reasoning-source negative tests: 79")
print("CUDA adapter negative tests: 19")
print("Total Block 3 negative tests: 98")
print("Synthetic reasoning tensor compatibility: TESTED")
print("Real SmolVLA forward pass: NOT EXECUTED")
print("Non-oracle generator: UNVERIFIED")
print("Oracle-free runtime data flow: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 33 BLOCK 3 CUDA VERIFICATION COMPLETE")
