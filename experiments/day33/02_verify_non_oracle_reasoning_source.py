"""Day 33 Block 2 — Non-oracle reasoning-source contract tests.

Uses a real, locally bound LIBERO-Spatial TRAIN observation.

Separates diagnostic source consistency from:
- live causal availability,
- authenticated runtime task instructions,
- non-oracle model-generated reasoning,
- authorization for reasoning-adapter conditioning.

No generation, optimizer, learned training, or checkpoint loading.
"""

from pathlib import Path
from dataclasses import replace
from datetime import datetime
from unittest.mock import patch
import ast
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASELINE = "7a44601"

SCRIPT = (
    "experiments/day33/"
    "02_verify_non_oracle_reasoning_source.py"
)
MODULE = (
    "src/reasoning/"
    "non_oracle_reasoning_source.py"
)
EVIDENCE = (
    "outputs/day33/"
    "02_non_oracle_reasoning_source.json"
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


def status():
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

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 33 BLOCK 2 — NON-ORACLE REASONING SOURCE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 closing commit",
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
    status() == {"?? " + SCRIPT},
    "Unexpected working-tree modifications: "
    + repr(sorted(status())),
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

for relative in (MODULE, EVIDENCE):
    require(
        not (ROOT / relative).exists(),
        "Refusing to overwrite: " + relative,
    )

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Block 1 closing commit verified")
print("PASS: repository synchronized")
print("PASS: exact initial artifact scope")
print("PASS: no unrelated modifications")


section("1. VERIFY DAY 33 BLOCK 1 EVIDENCE")

b1 = read_json(
    "outputs/day33/01_non_oracle_inference_audit.json"
)

day32 = read_json(
    "outputs/day32/04_final_gate_review.json"
)

require(
    b1["research_day"] == 33
    and b1["block"] == 1,
    "Block 1 research identity mismatch",
)

require(
    b1["status"] ==
    "NON_ORACLE_INFERENCE_SOURCE_AUDIT_PASSED",
    "Block 1 research audit incomplete",
)

require(
    b1["baseline_commit"] == "907477c",
    "Block 1 starting commit mismatch",
)

require(
    b1["tracked_python_files_inspected"] == 237,
    "Previous source inventory mismatch",
)

require(
    b1["source_parse_failures"] == [],
    "Previous Python parsing errors recorded",
)

require(
    day32["status"] == "DAY32_EVIDENCE_REVIEW_PASSED",
    "Day 32 final evidence incomplete",
)

require(
    day32["total_negative_tests_passed"] == 129,
    "Day 32 negative-test evidence mismatch",
)

for record in (b1, day32):
    for field in (
        "non_oracle_reasoning_generator_verified",
        "runtime_instruction_authenticated",
        "full_smolvla_integration_verified",
        "global_adapter_enforcement_verified",
        "adapter_conditioning_authorized",
        "training_readiness",
        "training_performed",
    ):
        require(
            record[field] is False,
            "Unsupported previous research claim: " + field,
        )

    require(
        record["optimizer_steps"] == 0,
        "Unexpected previous optimizer steps",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            "Research gate prematurely promoted: " + gate,
        )

print("PASS: Day 33 Block 1 evidence verified")
print("PASS: 237 Python files previously inspected")
print("PASS: no verified non-oracle generator")
print("PASS: no verified full SmolVLA integration")
print("PASS: adapter conditioning DENIED")


section("2. IMPLEMENT DIAGNOSTIC REASONING SOURCE CONTRACT")

module_source = '''"""Diagnostic non-oracle reasoning-source boundary.

A locally consistent LIBERO demonstration record does NOT
establish live causal availability, trusted instruction
acquisition, or existence of a non-oracle generator.

This module contains no reasoning-generation algorithm.
It must not produce reasoning tokens or authorize adapter
conditioning from caller-controlled source assertions.
"""

from dataclasses import dataclass

from src.reasoning.bound_instruction_contract import (
    LocalObservationInstructionRecord,
)

from src.reasoning.instruction_acquisition_evidence import (
    InstructionAcquisitionClaim,
    build_untrusted_local_acquisition_claim,
    audit_untrusted_acquisition_claim,
)


DIAGNOSTIC_ORIGIN = (
    "descriptor_bound_local_libero_hdf5_diagnostic"
)

EXPECTED_OBSERVATION_FIELDS = (
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
)

UNTRUSTED_REASONING_FIELDS = (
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

UNVERIFIED_ASSERTIONS = (
    "asserted_non_oracle_generator",
    "asserted_causally_available",
    "asserted_runtime_authenticated",
    "asserted_oracle_free",
    "asserted_adapter_authorized",
)


@dataclass(frozen=True)
class DiagnosticReasoningSourceClaim:
    acquisition_claim: InstructionAcquisitionClaim

    origin_kind: str
    episode_id: str
    timestep: int

    instruction_sha256: str
    observation_sha256: str
    local_binding_sha256: str

    observation_fields: tuple[str, ...]

    generator_output: object | None = None
    external_reasoning_ids: object | None = None
    offline_gold_reasoning: object | None = None
    expert_actions: object | None = None
    future_observations: object | None = None
    future_actions: object | None = None
    success_feedback: object | None = None
    evaluation_metrics: object | None = None
    prior_history: object | None = None
    external_task_instruction: object | None = None
    claimed_generator_name: object | None = None
    claimed_checkpoint_path: object | None = None
    claimed_input_timestamp: object | None = None
    claimed_authenticated_session: object | None = None
    claimed_issuer_signature: object | None = None
    model_reasoning_logits: object | None = None

    asserted_non_oracle_generator: bool = False
    asserted_causally_available: bool = False
    asserted_runtime_authenticated: bool = False
    asserted_oracle_free: bool = False
    asserted_adapter_authorized: bool = False


@dataclass(frozen=True)
class DiagnosticReasoningSourceDecision:
    local_instruction_consistent: bool
    local_observation_consistent: bool
    local_episode_timestep_consistent: bool
    local_binding_consistent: bool

    live_causal_availability_verified: bool
    runtime_instruction_authenticated: bool
    non_oracle_generator_verified: bool
    oracle_free_runtime_dataflow_verified: bool
    generated_reasoning_verified: bool
    adapter_conditioning_authorized: bool

    status: str


def build_local_diagnostic_reasoning_claim(record):
    """Build a non-authoritative claim from a local record."""

    if not isinstance(
        record,
        LocalObservationInstructionRecord,
    ):
        raise TypeError(
            "Expected LocalObservationInstructionRecord"
        )

    acquisition = build_untrusted_local_acquisition_claim(
        record
    )

    local = acquisition.local_claim

    return DiagnosticReasoningSourceClaim(
        acquisition_claim=acquisition,
        origin_kind=DIAGNOSTIC_ORIGIN,
        episode_id=local.episode_id,
        timestep=local.timestep,
        instruction_sha256=local.instruction_sha256,
        observation_sha256=local.observation_sha256,
        local_binding_sha256=local.local_binding_sha256,
        observation_fields=EXPECTED_OBSERVATION_FIELDS,
    )


def audit_local_diagnostic_reasoning_source(record, claim):
    """Check local source consistency only.

    Never authenticate a live instruction, verify a generator,
    create reasoning IDs, or authorize reasoning conditioning.
    """

    if not isinstance(
        claim,
        DiagnosticReasoningSourceClaim,
    ):
        raise TypeError(
            "Expected DiagnosticReasoningSourceClaim"
        )

    if not isinstance(
        claim.acquisition_claim,
        InstructionAcquisitionClaim,
    ):
        raise TypeError(
            "Invalid embedded acquisition claim"
        )

    if claim.origin_kind != DIAGNOSTIC_ORIGIN:
        raise PermissionError(
            "Unsupported reasoning-source origin"
        )

    for field in UNTRUSTED_REASONING_FIELDS:
        if getattr(claim, field) is not None:
            raise PermissionError(
                "Unverified reasoning input rejected: " + field
            )

    for field in UNVERIFIED_ASSERTIONS:
        if getattr(claim, field) is not False:
            raise PermissionError(
                "Unverified reasoning assertion rejected: " + field
            )

    acquisition_decision = audit_untrusted_acquisition_claim(
        record,
        claim.acquisition_claim,
    )

    local = claim.acquisition_claim.local_claim

    if (
        claim.episode_id != local.episode_id
        or type(claim.timestep) is not int
        or claim.timestep != local.timestep
    ):
        raise ValueError(
            "Reasoning-source episode/timestep mismatch"
        )

    for field in (
        "instruction_sha256",
        "observation_sha256",
        "local_binding_sha256",
    ):
        if getattr(claim, field) != getattr(local, field):
            raise ValueError(
                "Reasoning-source fingerprint mismatch: " + field
            )

    if (
        type(claim.observation_fields) is not tuple
        or claim.observation_fields !=
        EXPECTED_OBSERVATION_FIELDS
    ):
        raise ValueError(
            "Unexpected reasoning-source observation fields"
        )

    if not (
        acquisition_decision.local_instruction_consistent
        and acquisition_decision.local_observation_consistent
        and acquisition_decision.episode_timestep_locally_consistent
        and acquisition_decision.local_binding_consistent
    ):
        raise PermissionError(
            "Local source consistency is incomplete"
        )

    if (
        acquisition_decision.runtime_instruction_authenticated
        is not False
        or acquisition_decision.adapter_conditioning_authorized
        is not False
    ):
        raise PermissionError(
            "Diagnostic acquisition cannot establish runtime trust"
        )

    return DiagnosticReasoningSourceDecision(
        local_instruction_consistent=True,
        local_observation_consistent=True,
        local_episode_timestep_consistent=True,
        local_binding_consistent=True,

        live_causal_availability_verified=False,
        runtime_instruction_authenticated=False,
        non_oracle_generator_verified=False,
        oracle_free_runtime_dataflow_verified=False,
        generated_reasoning_verified=False,
        adapter_conditioning_authorized=False,

        status="LOCAL_DIAGNOSTIC_ONLY_NO_NON_ORACLE_GENERATOR",
    )


def require_non_oracle_reasoning_source(record, claim):
    """Deny genuine reasoning use until independently verified."""

    audit_local_diagnostic_reasoning_source(record, claim)

    raise PermissionError(
        "Non-oracle reasoning source denied: "
        "no independently verified live causal input "
        "and no verified non-oracle generator"
    )


def require_reasoning_conditioning_from_source(record, claim):
    """Keep adapter authorization separate and fail-closed."""

    audit_local_diagnostic_reasoning_source(record, claim)

    raise PermissionError(
        "Reasoning conditioning denied: "
        "diagnostic local input cannot authorize an adapter"
    )
'''

ast.parse(module_source)

module_path = ROOT / MODULE
module_path.parent.mkdir(parents=True, exist_ok=True)

with module_path.open("x", encoding="utf-8") as stream:
    stream.write(module_source.rstrip("\n") + "\n")

print("PASS: diagnostic reasoning-source contract created")
print("PASS: no reasoning-generation algorithm introduced")
print("PASS: unverified generator claims rejected")
print("PASS: oracle-related inputs prohibited")
print("PASS: authorization remains fail-closed")


section("3. REOPEN REAL LIBERO TRAIN OBSERVATION")

from src.reasoning.bound_instruction_contract import (
    read_local_observation_instruction,
)

from src.reasoning.non_oracle_reasoning_source import (
    DiagnosticReasoningSourceClaim,
    build_local_diagnostic_reasoning_claim,
    audit_local_diagnostic_reasoning_source,
    require_non_oracle_reasoning_source,
    require_reasoning_conditioning_from_source,
)

day31_source = read_json(
    "outputs/day31/01_instruction_acquisition_audit.json"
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
    claim.episode_id == "demo_0"
    and claim.timestep == 19,
    "Unexpected LIBERO source identity",
)

for field in (
    "instruction_sha256",
    "observation_sha256",
    "local_binding_sha256",
):
    require(
        getattr(claim, field) == day31_source[field],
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
        "Local consistency incomplete: " + field,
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
        "Unverified reasoning property promoted: " + field,
    )

require(
    decision.status ==
    "LOCAL_DIAGNOSTIC_ONLY_NO_NON_ORACLE_GENERATOR",
    "Unexpected reasoning-source decision",
)

print("PASS: real LIBERO-Spatial TRAIN sample reopened")
print("Episode:", claim.episode_id)
print("Timestep:", claim.timestep)
print("PASS: three local fingerprints agree with Day 31")
print("PASS: local diagnostic consistency verified")
print("PASS: live causal availability remains UNVERIFIED")
print("PASS: non-oracle generation remains UNVERIFIED")


section("4. DEFINE NEGATIVE-TEST HARNESS")

source_test_names = []


def reject_source(name, operation):
    try:
        operation()
    except (PermissionError, ValueError, TypeError) as error:
        require(
            bool(str(error)),
            "Rejected input has no explanation: " + name,
        )
    else:
        raise AssertionError(
            "Unsafe reasoning source accepted: " + name
        )

    source_test_names.append(name)
    print("PASS:", name)


section("5. REJECT UNTRUSTED REASONING CONTENT")

untrusted_fields = (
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

for field in untrusted_fields:
    for label, value in (
        ("nonempty", "untrusted_payload"),
        ("empty", ""),
    ):
        altered = replace(
            claim,
            **{field: value},
        )

        reject_source(
            f"{field} {label} rejected",
            lambda altered=altered:
                audit_local_diagnostic_reasoning_source(
                    record,
                    altered,
                ),
        )

print(
    "PASS: rejected untrusted content cases:",
    len(source_test_names),
)


section("6. REJECT UNSUPPORTED TRUST ASSERTIONS")

for field in (
    "asserted_non_oracle_generator",
    "asserted_causally_available",
    "asserted_runtime_authenticated",
    "asserted_oracle_free",
    "asserted_adapter_authorized",
):
    for value in (True, 1, "true"):
        altered = replace(
            claim,
            **{field: value},
        )

        reject_source(
            f"{field}={value!r} rejected",
            lambda altered=altered:
                audit_local_diagnostic_reasoning_source(
                    record,
                    altered,
                ),
        )

print("PASS: all caller-declared trust assertions rejected")


section("7. TEST EPISODE AND SOURCE SUBSTITUTION")

direct_mutations = (
    (
        "caller-selected reasoning origin",
        {"origin_kind": "caller_supplied_reasoning"},
    ),
    (
        "claimed live policy origin",
        {"origin_kind": "live_policy_inference"},
    ),
    (
        "claimed trained model origin",
        {"origin_kind": "trained_reasoning_generator"},
    ),
    (
        "empty source classification",
        {"origin_kind": ""},
    ),
    (
        "other episode identity",
        {"episode_id": "demo_999"},
    ),
    (
        "empty episode identity",
        {"episode_id": ""},
    ),
    (
        "stale timestep",
        {"timestep": claim.timestep - 1},
    ),
    (
        "future timestep",
        {"timestep": claim.timestep + 1},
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
        "modified local binding",
        {"local_binding_sha256": "0" * 64},
    ),
    (
        "missing camera observation field",
        {
            "observation_fields": (
                "observation.images.image",
                "observation.state",
            )
        },
    ),
    (
        "additional unverified field",
        {
            "observation_fields":
                claim.observation_fields + ("future_state",)
        },
    ),
    (
        "reordered observation fields",
        {
            "observation_fields":
                tuple(reversed(claim.observation_fields))
        },
    ),
    (
        "list-based observation field declaration",
        {
            "observation_fields":
                list(claim.observation_fields)
        },
    ),
)

for name, updates in direct_mutations:
    altered = replace(claim, **updates)

    reject_source(
        name + " rejected",
        lambda altered=altered:
            audit_local_diagnostic_reasoning_source(
                record,
                altered,
            ),
    )

print("PASS: episode, timestep, fingerprint and field checks")


section("8. TEST EMBEDDED ACQUISITION CONTAMINATION")

acquisition_mutations = (
    (
        "caller-supplied instruction issuer",
        {"issuer_id": "self_declared_issuer"},
    ),
    (
        "caller-supplied runtime session",
        {"session_id": "self_declared_session"},
    ),
    (
        "caller-supplied verification key",
        {"issuer_public_key": "forged_key"},
    ),
    (
        "caller-supplied signature",
        {"signature": "forged_signature"},
    ),
    (
        "caller-supplied replay nonce",
        {"nonce": "self_attested_nonce"},
    ),
    (
        "caller-asserted runtime authentication",
        {"asserted_runtime_authenticated": True},
    ),
    (
        "caller-asserted freshness",
        {"asserted_fresh": True},
    ),
    (
        "caller-asserted replay protection",
        {"asserted_replay_free": True},
    ),
    (
        "offline reasoning contamination",
        {"offline_gold_reasoning": [0, 0, 0, 0, 0]},
    ),
)

for name, updates in acquisition_mutations:
    modified_acquisition = replace(
        claim.acquisition_claim,
        **updates,
    )

    altered = replace(
        claim,
        acquisition_claim=modified_acquisition,
    )

    reject_source(
        name + " rejected",
        lambda altered=altered:
            audit_local_diagnostic_reasoning_source(
                record,
                altered,
            ),
    )

modified_local = replace(
    claim.acquisition_claim.local_claim,
    instruction="replace the actual task instruction",
)

modified_acquisition = replace(
    claim.acquisition_claim,
    local_claim=modified_local,
)

reject_source(
    "embedded instruction replacement rejected",
    lambda:
        audit_local_diagnostic_reasoning_source(
            record,
            replace(
                claim,
                acquisition_claim=modified_acquisition,
            ),
        ),
)

reject_source(
    "dictionary reasoning claim rejected",
    lambda:
        audit_local_diagnostic_reasoning_source(
            record,
            dict(claim.__dict__),
        ),
)

reject_source(
    "invalid acquisition claim rejected",
    lambda:
        audit_local_diagnostic_reasoning_source(
            record,
            replace(claim, acquisition_claim={}),
        ),
)

reject_source(
    "invalid source record rejected",
    lambda:
        audit_local_diagnostic_reasoning_source(
            {},
            claim,
        ),
)

reject_source(
    "invalid diagnostic claim construction rejected",
    lambda:
        build_local_diagnostic_reasoning_claim({}),
)

reject_source(
    "valid local claim cannot verify non-oracle generation",
    lambda:
        require_non_oracle_reasoning_source(
            record,
            claim,
        ),
)

reject_source(
    "valid local claim cannot authorize conditioning",
    lambda:
        require_reasoning_conditioning_from_source(
            record,
            claim,
        ),
)

require(
    len(source_test_names) >= 70,
    "Insufficient reasoning-source negative tests",
)

require(
    len(source_test_names) ==
    len(set(source_test_names)),
    "Duplicate negative test names",
)

print(
    "PASS: reasoning-source negative tests:",
    len(source_test_names),
)


section("9. VERIFY CPU ADAPTER AUTHORIZATION REGRESSIONS")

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

torch.manual_seed(3302)

projection = torch.nn.Linear(8, 64)

adapter = ReasoningStateAdapter(
    vocab_sizes=(5, 4, 5, 6, 5),
    hidden_size=64,
)

projection.eval().requires_grad_(False)
adapter.eval().requires_grad_(False)

state = torch.zeros(1, 8)

reasoning_ids = torch.zeros(
    1,
    5,
    dtype=torch.long,
)

batch = {
    "observation.images.image": torch.zeros(1, 3, 8, 8),
    "observation.images.image2": torch.zeros(1, 3, 8, 8),
    "observation.state": state,
    "task": [
        claim.acquisition_claim.local_claim.instruction
    ],
}

stamps = TemporalProvenanceBoundary.make_untrusted_claims(
    batch,
    episode_id=claim.episode_id,
    timestep=claim.timestep,
)

projection_before = [
    parameter.detach().clone()
    for parameter in projection.parameters()
]

adapter_before = [
    parameter.detach().clone()
    for parameter in adapter.parameters()
]

hook_count_before = len(projection._forward_hooks)

with torch.inference_mode():
    output_before = projection(state).detach().clone()

adapter_test_names = []


def reject_adapter(name, operation):
    try:
        operation()
    except (PermissionError, TypeError, ValueError) as error:
        require(
            bool(str(error)),
            "Adapter rejection explanation missing",
        )
    else:
        raise AssertionError(
            "Unauthorized adapter operation accepted: " + name
        )

    adapter_test_names.append(name)
    print("PASS:", name)


def direct_attempt():
    with inject_reasoning_at_state_projection(
        projection,
        adapter,
        reasoning_ids,
    ):
        raise AssertionError(
            "Unauthorized direct injection entered"
        )


def inference_attempt():
    with guarded_inference_adapter_injection(
        projection,
        adapter,
        batch,
        reasoning_ids=reasoning_ids,
    ):
        raise AssertionError(
            "Unauthorized inference injection entered"
        )


def temporal_attempt():
    with guarded_temporal_adapter_injection(
        projection,
        adapter,
        batch,
        stamps,
        claimed_episode_id=claim.episode_id,
        claimed_timestep=claim.timestep,
        reasoning_ids=reasoning_ids,
    ):
        raise AssertionError(
            "Unauthorized temporal injection entered"
        )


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
                reasoning_ids=reasoning_ids,
            ),
    )

    reject_adapter(
        "historical direct injection denied",
        direct_attempt,
    )

    reject_adapter(
        "guarded inference injection denied",
        inference_attempt,
    )

    reject_adapter(
        "guarded temporal injection denied",
        temporal_attempt,
    )

    require(
        hook_spy.call_count == 0,
        "Unexpected tested forward-hook registration",
    )

with torch.inference_mode():
    output_after = projection(state).detach().clone()

require(
    torch.equal(output_before, output_after),
    "Projection output changed",
)

require(
    len(projection._forward_hooks) == hook_count_before,
    "Projection hooks changed",
)

for previous, current in zip(
    projection_before,
    projection.parameters(),
):
    require(
        torch.equal(previous, current.detach()),
        "Projection parameters changed",
    )

for previous, current in zip(
    adapter_before,
    adapter.parameters(),
):
    require(
        torch.equal(previous, current.detach()),
        "Adapter parameters changed",
    )

require(
    all(
        p.grad is None
        for p in (
            list(projection.parameters())
            + list(adapter.parameters())
        )
    ),
    "Unexpected gradients",
)

require(
    len(adapter_test_names) == 4,
    "Expected four adapter regressions",
)

print("PASS: four adapter regression tests")
print("PASS: tested projection output unchanged")
print("PASS: projection and adapter parameters unchanged")
print("PASS: no tested hook-registration attempts")


section("10. VERIFY TEST TOTALS")

total = (
    len(source_test_names)
    + len(adapter_test_names)
)

require(
    total >= 74,
    "Unexpectedly narrow test coverage",
)

print("Reasoning-source negative tests:", len(source_test_names))
print("Adapter regression tests:", len(adapter_test_names))
print("Total Block 2 negative tests:", total)

print(
    "NOTE: passing rejection tests do not establish "
    "a non-oracle reasoning generator."
)


section("11. PRESERVE SCIENTIFIC RESTRICTIONS")

require(
    decision.non_oracle_generator_verified is False,
    "Non-oracle generator incorrectly verified",
)

require(
    decision.live_causal_availability_verified is False,
    "Live causal availability incorrectly verified",
)

require(
    decision.oracle_free_runtime_dataflow_verified is False,
    "Oracle-free inference incorrectly verified",
)

require(
    decision.runtime_instruction_authenticated is False,
    "Runtime instruction incorrectly authenticated",
)

require(
    decision.adapter_conditioning_authorized is False,
    "Adapter conditioning incorrectly authorized",
)

print("Live causal input availability: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Oracle-free runtime data flow: UNVERIFIED")
print("Trusted runtime instruction authenticity: UNVERIFIED")
print("Full SmolVLA integration: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer created: NO")
print("Optimizer steps: ZERO")
print("Learned training: NOT PERFORMED")


section("12. SAVE STRUCTURED RESEARCH EVIDENCE")

evidence = {
    "research_day": 33,
    "block": 2,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status":
        "NON_ORACLE_REASONING_SOURCE_CONTRACT_TESTS_PASSED",

    "source_kind":
        "descriptor_bound_local_libero_hdf5_diagnostic",
    "source_episode": claim.episode_id,
    "source_timestep": claim.timestep,
    "instruction_sha256": claim.instruction_sha256,
    "observation_sha256": claim.observation_sha256,
    "local_binding_sha256": claim.local_binding_sha256,

    "local_instruction_consistency_verified": True,
    "local_observation_consistency_verified": True,
    "local_binding_consistency_verified": True,

    "diagnostic_reasoning_source_contract_implemented": True,
    "caller_supplied_reasoning_rejected": True,
    "offline_gold_reasoning_rejected": True,
    "expert_action_input_rejected": True,
    "future_observation_input_rejected": True,
    "unsupported_generator_claims_rejected": True,

    "source_negative_tests_passed":
        len(source_test_names),
    "source_negative_test_names":
        source_test_names,
    "adapter_regression_tests_passed":
        len(adapter_test_names),
    "adapter_regression_test_names":
        adapter_test_names,
    "total_negative_tests_passed": total,

    "tested_forward_hook_registration_attempts": 0,
    "tested_projection_output_unchanged": True,
    "tested_projection_parameters_unchanged": True,
    "tested_adapter_parameters_unchanged": True,
    "parameter_gradients_absent": True,

    "live_causal_availability_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "oracle_free_runtime_dataflow_verified": False,
    "generated_reasoning_verified": False,
    "runtime_instruction_authenticated": False,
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

with (ROOT / EVIDENCE).open(
    "x",
    encoding="utf-8",
) as stream:
    json.dump(evidence, stream, indent=2)
    stream.write("\n")

require(
    status() == {
        "?? " + SCRIPT,
        "?? " + MODULE,
        "?? " + EVIDENCE,
    },
    "Unexpected working-tree changes after experiment",
)

print("PASS: structured Block 2 evidence saved")
print("PASS: exactly three experimental artifacts")
print("PASS: no unrelated repository modifications")


section("DAY 33 BLOCK 2 EXPERIMENT STATUS")

print("Block 1: CLOSED")
print("Block 2: TESTED; GIT CLOSURE PENDING")
print("Block 3: PENDING")
print("Block 4: PENDING")

print("Source negative tests:", len(source_test_names))
print("Adapter regression tests:", len(adapter_test_names))
print("Total negative tests:", total)

print("Live causal availability: UNVERIFIED")
print("Non-oracle generator: UNVERIFIED")
print("Oracle-free runtime data flow: UNVERIFIED")
print("Full SmolVLA integration: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 33 BLOCK 2 REASONING SOURCE TEST COMPLETE")
