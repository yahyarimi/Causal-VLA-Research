"""Day 30 Block 2: fail-closed adapter authorization integration.

Updates the three existing adapter-injection entry points.
Runs CPU-only authorization and parameter-integrity tests.

No approved reasoning source exists. Every adapter-injection
request remains denied, including the historical direct hook.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
from unittest.mock import patch
import ast
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASELINE = "9408cfa"

CENTRAL = (
    ROOT /
    "src/reasoning/adapter_authorization.py"
)

DIRECT = (
    ROOT /
    "src/reasoning/learned_state_adapter.py"
)

INFERENCE = (
    ROOT /
    "src/reasoning/inference_adapter_guard.py"
)

TEMPORAL = (
    ROOT /
    "src/reasoning/temporal_adapter_guard.py"
)

REPORT = (
    ROOT /
    "outputs/day30/02_central_adapter_authorization.json"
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


def replace_once(text, old, new, name):
    require(
        text.count(old) == 1,
        "Unexpected source structure: " + name,
    )
    return text.replace(old, new, 1)


section("DAY 30 BLOCK 2 — CENTRAL ADAPTER AUTHORIZATION")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 commit",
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
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    ) == {
        "?? experiments/day30/02_verify_central_adapter_authorization.py"
    },
    "Unexpected working-tree changes",
)

require(
    not CENTRAL.exists(),
    "Central authorization module already exists",
)

require(
    not REPORT.exists(),
    "Block 2 evidence already exists",
)

print("PASS: Block 1 baseline verified")
print("PASS: repository synchronized")
print("PASS: expected initial artifact scope")


section("1. VERIFY PREVIOUS AUDIT EVIDENCE")

previous = json.loads(
    (
        ROOT /
        "outputs/day30/01_adapter_hook_audit.json"
    ).read_text(encoding="utf-8")
)

require(
    previous["status"] ==
    "ADAPTER_HOOK_STATIC_AUDIT_PASSED",
    "Block 1 audit not verified",
)

require(
    previous["direct_forward_hook_registrations"] == 1,
    "Unexpected hook inventory",
)

require(
    previous["direct_injection_function_call_sites"] == 15,
    "Unexpected historical caller inventory",
)

for name in ("G5", "G6", "G7"):
    require(
        previous["gates"][name] == "UNVERIFIED",
        f"{name} unexpectedly promoted",
    )

require(
    previous["training_readiness"] is False,
    "Training prematurely authorized",
)

print("PASS: Block 1 source audit verified")
print("PASS: fifteen historical direct callers identified")
print("PASS: training remains unauthorized")


section("2. PREPARE CENTRAL AUTHORIZATION MODULE")

central_source = '''"""Central fail-closed adapter authorization boundary.

Current policy: no reasoning-conditioned adapter injection
is authorized through the reviewed research interfaces.

Local hashes, offline labels, task text, and caller-supplied
reasoning IDs do not grant authorization.

This is not a global restriction on arbitrary PyTorch hooks
or on code capable of monkey-patching the implementation.
"""

import torch
from torch import nn


class AdapterAuthorizationBoundary:
    """Single deny-by-default entry point for reviewed interfaces."""

    ENTRYPOINTS = frozenset({
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    })

    @staticmethod
    def require_authorized_injection(
        *,
        entrypoint,
        state_projection,
        adapter,
        reasoning_ids=None,
    ):
        if entrypoint not in AdapterAuthorizationBoundary.ENTRYPOINTS:
            raise ValueError(
                "Unknown adapter-injection entry point"
            )

        if not isinstance(state_projection, nn.Module):
            raise TypeError(
                "State projection must be a torch module"
            )

        if not isinstance(adapter, nn.Module):
            raise TypeError(
                "Reasoning adapter must be a torch module"
            )

        if (
            reasoning_ids is not None
            and not isinstance(reasoning_ids, torch.Tensor)
        ):
            raise TypeError(
                "Reasoning IDs must be a tensor or None"
            )

        raise PermissionError(
            "Adapter injection denied: no authenticated "
            "runtime instruction, validated non-oracle "
            "reasoning source, and reviewed integration exist"
        )
'''

ast.parse(central_source)

print("PASS: centralized authorization module prepared")


section("3. PREPARE HISTORICAL DIRECT-HOOK PROTECTION")

direct_original = DIRECT.read_text(encoding="utf-8")

direct_updated = replace_once(
    direct_original,
    "from torch import nn\n",
    (
        "from torch import nn\n\n"
        "from src.reasoning.adapter_authorization import (\n"
        "    AdapterAuthorizationBoundary,\n"
        ")\n"
    ),
    "historical direct-hook import",
)

direct_updated = replace_once(
    direct_updated,
    '    calls = {"count": 0}\n',
    '''    # Day 30: deny before registering any forward hook.
    # Historical diagnostic code remains below for audit,
    # but cannot be entered through this public interface.
    AdapterAuthorizationBoundary.require_authorized_injection(
        entrypoint="historical_direct",
        state_projection=state_projection,
        adapter=adapter,
        reasoning_ids=reasoning_ids,
    )

    # Independent fallback if the central policy is changed.
    raise PermissionError(
        "Historical direct adapter injection is not authorized"
    )

    calls = {"count": 0}
''',
    "historical direct-hook authorization",
)

ast.parse(direct_updated)

print("PASS: direct hook requires authorization before registration")
print("PASS: independent fail-closed fallback prepared")


section("4. PREPARE INFERENCE-GUARD INTEGRATION")

inference_original = INFERENCE.read_text(encoding="utf-8")

inference_updated = replace_once(
    inference_original,
    "from contextlib import contextmanager\n",
    (
        "from contextlib import contextmanager\n\n"
        "from src.reasoning.adapter_authorization import (\n"
        "    AdapterAuthorizationBoundary,\n"
        ")\n"
    ),
    "inference guard import",
)

inference_updated = replace_once(
    inference_updated,
    "    # Authorization occurs before any forward hook is installed.\n",
    '''    # Central policy denies before any adapter hook can be installed.
    AdapterAuthorizationBoundary.require_authorized_injection(
        entrypoint="inference_guard",
        state_projection=state_projection,
        adapter=adapter,
        reasoning_ids=reasoning_ids,
    )

    # Additional historical source checks remain below.
    # No separate authorization override is introduced.
    # Authorization occurs before any forward hook is installed.
''',
    "inference guard central authorization",
)

ast.parse(inference_updated)

print("PASS: inference guard connected to central boundary")


section("5. PREPARE TEMPORAL-GUARD INTEGRATION")

temporal_original = TEMPORAL.read_text(encoding="utf-8")

temporal_updated = replace_once(
    temporal_original,
    "from contextlib import contextmanager\n",
    (
        "from contextlib import contextmanager\n\n"
        "from src.reasoning.adapter_authorization import (\n"
        "    AdapterAuthorizationBoundary,\n"
        ")\n"
    ),
    "temporal guard import",
)

temporal_updated = replace_once(
    temporal_updated,
    "    # All current temporal evidence is self-attested.\n",
    '''    # Central policy denies before any adapter hook can be installed.
    AdapterAuthorizationBoundary.require_authorized_injection(
        entrypoint="temporal_guard",
        state_projection=projection,
        adapter=adapter,
        reasoning_ids=reasoning_ids,
    )

    # Existing temporal checks remain available for
    # independent provenance auditing.
    # All current temporal evidence is self-attested.
''',
    "temporal guard central authorization",
)

ast.parse(temporal_updated)

print("PASS: temporal guard connected to central boundary")


section("6. APPLY SOURCE CHANGES")

updates = {
    CENTRAL: central_source,
    DIRECT: direct_updated,
    INFERENCE: inference_updated,
    TEMPORAL: temporal_updated,
}

for path, source in updates.items():
    ast.parse(source)

for path, source in updates.items():
    path.write_text(
        source.rstrip("\n") + "\n",
        encoding="utf-8",
    )

print("PASS: four source modules written")
print("PASS: all modified Python modules parse correctly")


section("7. IMPORT REVIEWED AUTHORIZATION INTERFACES")

import torch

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

print("PASS: centralized authorization imports successfully")
print("PASS: historical adapter module still imports")
print("PASS: inference and temporal guards still import")


section("8. PREPARE FROZEN CPU DIAGNOSTIC MODULES")

torch.manual_seed(3002)
torch.set_num_threads(2)

projection = torch.nn.Linear(8, 960)
adapter = ReasoningStateAdapter(
    vocab_sizes=(5, 4, 5, 6, 5),
    hidden_size=960,
)

projection.requires_grad_(False)
adapter.requires_grad_(False)

projection.eval()
adapter.eval()

state = torch.zeros(
    1, 8,
    dtype=torch.float32,
)

reasoning_ids = torch.zeros(
    1, 5,
    dtype=torch.long,
)

batch = {
    "observation.images.image": torch.zeros(
        1, 3, 8, 8
    ),
    "observation.images.image2": torch.zeros(
        1, 3, 8, 8
    ),
    "observation.state": state,
    "task": ["diagnostic instruction only"],
}

stamps = TemporalProvenanceBoundary.make_untrusted_claims(
    batch,
    episode_id="demo_0",
    timestep=19,
)


def model_hash(module):
    digest = sha256()

    for name, parameter in sorted(
        module.state_dict().items()
    ):
        tensor = (
            parameter.detach()
            .cpu()
            .contiguous()
        )

        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()


projection_hash_before = model_hash(projection)
adapter_hash_before = model_hash(adapter)

hook_count_before = len(projection._forward_hooks)

with torch.inference_mode():
    output_before = projection(state).detach().clone()

print("PASS: frozen diagnostic projection initialized")
print("PASS: frozen reasoning adapter initialized")
print("PASS: baseline module fingerprints captured")


section("9. TEST CENTRAL AUTHORIZATION REJECTIONS")

negative_tests = 0
negative_names = []


def reject(name, operation, expected_error=PermissionError):
    global negative_tests

    hook_count = len(projection._forward_hooks)

    try:
        operation()
    except expected_error:
        pass
    else:
        raise AssertionError(
            "Unauthorized operation was accepted: " + name
        )

    require(
        len(projection._forward_hooks) == hook_count,
        "Rejected request changed forward hooks: " + name,
    )

    negative_tests += 1
    negative_names.append(name)
    print("PASS:", name)


def invoke_direct(ids):
    with inject_reasoning_at_state_projection(
        projection,
        adapter,
        ids,
    ):
        raise AssertionError(
            "Unauthorized direct hook context entered"
        )


def invoke_inference(ids=None):
    with guarded_inference_adapter_injection(
        projection,
        adapter,
        batch,
        reasoning_ids=ids,
    ):
        raise AssertionError(
            "Unauthorized inference guard entered"
        )


def invoke_temporal(ids=None):
    with guarded_temporal_adapter_injection(
        projection,
        adapter,
        batch,
        stamps,
        claimed_episode_id="demo_0",
        claimed_timestep=19,
        reasoning_ids=ids,
    ):
        raise AssertionError(
            "Unauthorized temporal guard entered"
        )


reject(
    "central direct entry point denied",
    lambda: AdapterAuthorizationBoundary
    .require_authorized_injection(
        entrypoint="historical_direct",
        state_projection=projection,
        adapter=adapter,
        reasoning_ids=reasoning_ids,
    ),
)

reject(
    "central inference entry point denied",
    lambda: AdapterAuthorizationBoundary
    .require_authorized_injection(
        entrypoint="inference_guard",
        state_projection=projection,
        adapter=adapter,
    ),
)

reject(
    "central temporal entry point denied",
    lambda: AdapterAuthorizationBoundary
    .require_authorized_injection(
        entrypoint="temporal_guard",
        state_projection=projection,
        adapter=adapter,
    ),
)

reject(
    "historical direct injection denied",
    lambda: invoke_direct(reasoning_ids),
)

reject(
    "historical all-zero IDs denied",
    lambda: invoke_direct(torch.zeros_like(reasoning_ids)),
)

reject(
    "historical nonzero IDs denied",
    lambda: invoke_direct(torch.ones_like(reasoning_ids)),
)

reject(
    "inference guard without IDs denied",
    lambda: invoke_inference(),
)

reject(
    "inference guard with IDs denied",
    lambda: invoke_inference(reasoning_ids),
)

reject(
    "temporal guard without IDs denied",
    lambda: invoke_temporal(),
)

reject(
    "temporal guard with IDs denied",
    lambda: invoke_temporal(reasoning_ids),
)


section("10. TEST IMPORT ALIASES AND INVALID INPUTS")

from src.reasoning.learned_state_adapter import (
    inject_reasoning_at_state_projection as direct_alias,
)

reject(
    "historical imported alias denied",
    lambda: (
        direct_alias(
            projection,
            adapter,
            reasoning_ids,
        ).__enter__()
    ),
)

reject(
    "unknown authorization entry point rejected",
    lambda: AdapterAuthorizationBoundary
    .require_authorized_injection(
        entrypoint="unknown",
        state_projection=projection,
        adapter=adapter,
    ),
    ValueError,
)

reject(
    "invalid projection rejected",
    lambda: AdapterAuthorizationBoundary
    .require_authorized_injection(
        entrypoint="historical_direct",
        state_projection=object(),
        adapter=adapter,
    ),
    TypeError,
)

reject(
    "invalid adapter rejected",
    lambda: AdapterAuthorizationBoundary
    .require_authorized_injection(
        entrypoint="historical_direct",
        state_projection=projection,
        adapter=object(),
    ),
    TypeError,
)

reject(
    "invalid reasoning IDs rejected",
    lambda: AdapterAuthorizationBoundary
    .require_authorized_injection(
        entrypoint="historical_direct",
        state_projection=projection,
        adapter=adapter,
        reasoning_ids=[0, 0, 0, 0, 0],
    ),
    TypeError,
)


section("11. TEST INDEPENDENT FAIL-CLOSED FALLBACK")

# This deliberately simulates a coding mistake where the
# central check returns without raising.
#
# It tests the reviewed entry points, not resistance to a
# privileged attacker who can rewrite arbitrary Python code.

with patch.object(
    AdapterAuthorizationBoundary,
    "require_authorized_injection",
    return_value=None,
):
    reject(
        "direct injection fallback denies",
        lambda: invoke_direct(reasoning_ids),
    )

    reject(
        "inference guard fallback denies",
        lambda: invoke_inference(),
    )

    reject(
        "temporal guard fallback denies",
        lambda: invoke_temporal(),
    )

print("PASS: reviewed interfaces remain fail-closed")


section("12. VERIFY PARAMETER AND HOOK INTEGRITY")

with torch.inference_mode():
    output_after = projection(state).detach().clone()

require(
    torch.equal(output_before, output_after),
    "Projection output changed",
)

require(
    model_hash(projection) == projection_hash_before,
    "Projection parameters changed",
)

require(
    model_hash(adapter) == adapter_hash_before,
    "Adapter parameters changed",
)

require(
    len(projection._forward_hooks) == hook_count_before,
    "Unexpected forward hooks remain",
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

print("PASS: projection output unchanged")
print("PASS: projection parameters unchanged")
print("PASS: adapter parameters unchanged")
print("PASS: no unexpected hooks or gradients")


section("13. VERIFY TEST COUNTS AND RESEARCH LIMITS")

require(
    negative_tests == 18,
    "Expected eighteen authorization negative tests",
)

require(
    len(set(negative_names)) == 18,
    "Duplicate test identity",
)

require(
    "register_forward_hook" in
    DIRECT.read_text(encoding="utf-8"),
    "Historical prototype implementation unexpectedly removed",
)

print("PASS: eighteen negative authorization tests")
print("PASS: historical source retained for audit")
print("PASS: reviewed direct entry point now denies")

print(
    "NOTE: historical direct-injection experiments "
    "will not replay unchanged"
)

print(
    "NOTE: arbitrary PyTorch hooks or runtime "
    "monkey-patching remain outside this guarantee"
)

print("Global enforcement: UNVERIFIED")
print("Runtime instruction provenance: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")


section("14. SAVE BLOCK 2 EXPERIMENT EVIDENCE")

REPORT.parent.mkdir(parents=True, exist_ok=True)

evidence = {
    "research_day": 30,
    "block": 2,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "CENTRAL_ADAPTER_AUTHORIZATION_TESTS_PASSED",
    "authorization_policy": "deny_all_current_injections",
    "reviewed_entry_points": [
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    ],
    "central_boundary_integrated": True,
    "historical_direct_entry_point_denied": True,
    "previous_direct_hook_implementation_preserved": True,
    "historical_experiment_replay_unchanged": False,
    "negative_tests_passed": negative_tests,
    "negative_test_names": negative_names,
    "independent_fallback_tests_passed": 3,
    "projection_output_unchanged": True,
    "projection_parameters_unchanged": True,
    "adapter_parameters_unchanged": True,
    "unexpected_forward_hooks": 0,
    "parameter_gradients_absent": True,
    "compute_device": "cpu",
    "global_torch_hook_enforcement_verified": False,
    "dynamic_import_and_monkey_patch_resistance_verified": False,
    "full_smolvla_integration_verified": False,
    "runtime_instruction_authenticated": False,
    "original_dataset_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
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
    json.dumps(evidence, indent=2) + "\n",
    encoding="utf-8",
)

print("PASS: Block 2 research evidence saved")
print("Authorization negative tests:", negative_tests)
print("Compute device: CPU")
print("Training readiness: FALSE")
print("Block 2: TESTED; GIT CLOSURE PENDING")

section("DAY 30 BLOCK 2 TEST COMPLETE")
