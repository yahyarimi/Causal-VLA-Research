"""Day 31 Block 2: local instruction provenance contract tests.

Implements a diagnostic-only contract and tests it against a
real LIBERO TRAIN observation. No trusted runtime instruction
acquisition is claimed. No training or optimizer is used.
"""

from pathlib import Path
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from unittest.mock import patch
import ast
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASELINE = "ab9b966"
SCRIPT = (
    "experiments/day31/"
    "02_verify_runtime_instruction_provenance.py"
)
MODULE = "src/reasoning/runtime_instruction_provenance.py"
REPORT = "outputs/day31/02_runtime_instruction_provenance.json"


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
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 31 BLOCK 2 — RUNTIME INSTRUCTION PROVENANCE CONTRACT")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 1 baseline",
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
    "Unexpected working-tree changes",
)
require(
    not (ROOT / MODULE).exists(),
    "Provenance module already exists",
)
require(
    not (ROOT / REPORT).exists(),
    "Block 2 report already exists",
)

print("PASS: Block 1 commit verified")
print("PASS: repository synchronized")
print("PASS: expected initial artifact scope")


section("1. VERIFY DAY 31 BLOCK 1 EVIDENCE")

prior = json.loads(
    (
        ROOT / "outputs/day31/01_instruction_acquisition_audit.json"
    ).read_text(encoding="utf-8")
)

require(
    prior["status"] ==
    "INSTRUCTION_ACQUISITION_AUDIT_PASSED",
    "Block 1 audit incomplete",
)
require(
    prior["baseline_commit"] == "bb1de85",
    "Block 1 baseline mismatch",
)
require(
    prior["tracked_python_files_inspected"] >= 220,
    "Previous source inventory incomplete",
)
require(
    prior["runtime_instruction_authenticated"] is False,
    "Previous runtime authentication incorrectly claimed",
)
require(
    prior["adapter_conditioning_authorized"] is False,
    "Adapter authorization unexpectedly enabled",
)

for gate in ("G5", "G6", "G7"):
    require(
        prior["gates"][gate] == "UNVERIFIED",
        "Research gate prematurely promoted",
    )

print("PASS: Block 1 audit evidence verified")
print("PASS: instruction authenticity remains UNVERIFIED")
print("PASS: adapter conditioning remains DENIED")


section("2. IMPLEMENT DIAGNOSTIC-ONLY PROVENANCE CONTRACT")

source = '''"""Local instruction-provenance contract for research diagnostics.

This module validates consistency with a locally reread HDF5
observation. It does not authenticate external instruction
origin, physical capture time, robot runtime intent, or
reasoning-conditioned adapter inference.

A matching text string or caller-generated SHA-256 is not
independent provenance evidence.
"""

from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest

from src.reasoning.bound_instruction_contract import (
    LocalObservationInstructionRecord,
    verify_local_observation_instruction,
)


LOCAL_SOURCE = "local_hdf5_metadata"

SOURCE_CLASSES = frozenset({
    "caller_supplied_text",
    "local_hdf5_metadata",
    "offline_approved_annotation",
    "externally_authenticated_source",
    "current_runtime_instruction",
})


@dataclass(frozen=True)
class LocalInstructionProvenanceClaim:
    source_class: str
    episode_id: str
    timestep: int
    instruction: str
    instruction_sha256: str
    observation_sha256: str
    local_binding_sha256: str
    claimed_runtime_authenticated: bool = False
    external_attestation: str | None = None
    reasoning_labels: object | None = None


@dataclass(frozen=True)
class InstructionProvenanceDecision:
    local_instruction_consistent: bool
    local_observation_consistent: bool
    episode_timestep_consistent: bool
    local_binding_consistent: bool
    external_origin_authenticated: bool
    runtime_instruction_authenticated: bool
    reasoning_source_verified: bool
    adapter_conditioning_authorized: bool
    status: str


def _require_local_record(record):
    if not isinstance(
        record,
        LocalObservationInstructionRecord,
    ):
        raise TypeError(
            "Expected a local observation-instruction record"
        )

    result = verify_local_observation_instruction(record)

    if (
        result["local_instruction_consistency"] is not True
        or result["local_observation_consistency"] is not True
    ):
        raise ValueError(
            "Local observation-instruction continuity failed"
        )

    if (
        result["runtime_instruction_authenticated"] is not False
        or result["adapter_conditioning_authorized"] is not False
    ):
        raise PermissionError(
            "Local record cannot authorize runtime inference"
        )

    if (
        record.metadata_audit.runtime_instruction_authenticated
        is not False
        or record.metadata_audit.policy_instruction_authorized
        is not False
    ):
        raise PermissionError(
            "Local metadata cannot self-authorize inference"
        )

    if (
        record.source_receipt.reasoning_conditioning_authorized
        is not False
    ):
        raise PermissionError(
            "Source receipt cannot self-authorize conditioning"
        )

    return record


def build_local_diagnostic_claim(record):
    """Describe local metadata without conferring runtime trust."""
    record = _require_local_record(record)

    instruction = record.metadata_audit.language_instruction

    return LocalInstructionProvenanceClaim(
        source_class=LOCAL_SOURCE,
        episode_id=record.source_receipt.episode_id,
        timestep=record.source_receipt.timestep,
        instruction=instruction,
        instruction_sha256=sha256(
            instruction.encode("utf-8")
        ).hexdigest(),
        observation_sha256=(
            record.source_receipt.observation_sha256
        ),
        local_binding_sha256=record.local_binding_sha256,
    )


def audit_local_instruction_claim(record, claim):
    """Check local consistency; never authenticate runtime origin."""

    if not isinstance(
        claim,
        LocalInstructionProvenanceClaim,
    ):
        raise TypeError("Invalid instruction provenance claim")

    if type(claim.source_class) is not str:
        raise TypeError("Invalid instruction source class")

    if claim.source_class not in SOURCE_CLASSES:
        raise ValueError("Unknown instruction source class")

    if claim.source_class != LOCAL_SOURCE:
        raise PermissionError(
            "External, offline, and caller-selected source classes "
            "cannot be upgraded into local source evidence"
        )

    if claim.claimed_runtime_authenticated is not False:
        raise PermissionError(
            "Caller-attested runtime authentication is forbidden"
        )

    if claim.external_attestation is not None:
        raise PermissionError(
            "Unverified external attestations are not accepted"
        )

    if claim.reasoning_labels is not None:
        raise PermissionError(
            "Offline or gold reasoning labels cannot enter this "
            "instruction contract"
        )

    if type(claim.episode_id) is not str:
        raise TypeError("Episode identity must be text")

    if type(claim.timestep) is not int:
        raise TypeError("Timestep must be an integer")

    if type(claim.instruction) is not str:
        raise TypeError("Instruction must be text")

    for name in (
        "instruction_sha256",
        "observation_sha256",
        "local_binding_sha256",
    ):
        if type(getattr(claim, name)) is not str:
            raise TypeError(f"Invalid fingerprint type: {name}")

    record = _require_local_record(record)

    expected = {
        "episode_id": record.source_receipt.episode_id,
        "timestep": record.source_receipt.timestep,
        "instruction": record.metadata_audit.language_instruction,
        "instruction_sha256": sha256(
            record.metadata_audit.language_instruction.encode(
                "utf-8"
            )
        ).hexdigest(),
        "observation_sha256": (
            record.source_receipt.observation_sha256
        ),
        "local_binding_sha256": (
            record.local_binding_sha256
        ),
    }

    for name, value in expected.items():
        supplied = getattr(claim, name)

        if type(supplied) is not type(value):
            raise TypeError(f"Invalid claim type: {name}")

        if isinstance(value, str):
            same = compare_digest(supplied, value)
        else:
            same = supplied == value

        if not same:
            raise ValueError(
                f"Local instruction claim mismatch: {name}"
            )

    return InstructionProvenanceDecision(
        local_instruction_consistent=True,
        local_observation_consistent=True,
        episode_timestep_consistent=True,
        local_binding_consistent=True,
        external_origin_authenticated=False,
        runtime_instruction_authenticated=False,
        reasoning_source_verified=False,
        adapter_conditioning_authorized=False,
        status="LOCAL_CONSISTENCY_ONLY_RUNTIME_UNVERIFIED",
    )


def require_authenticated_runtime_instruction(record, claim):
    """Fail closed; no trusted runtime acquisition bridge exists."""
    audit_local_instruction_claim(record, claim)

    raise PermissionError(
        "Runtime instruction denied: local HDF5 consistency "
        "does not establish independently authenticated "
        "instruction acquisition"
    )
'''

ast.parse(source)

(ROOT / MODULE).write_text(
    source.rstrip("\n") + "\n",
    encoding="utf-8",
)

print("PASS: provenance module created")
print("PASS: source-class restrictions implemented")
print("PASS: local receipt and fingerprint checks implemented")
print("PASS: runtime authorization remains fail-closed")


section("3. READ REAL LIBERO-SPATIAL INSTRUCTION")

import torch

from src.reasoning.bound_instruction_contract import (
    read_local_observation_instruction,
)

from src.reasoning.runtime_instruction_provenance import (
    LocalInstructionProvenanceClaim,
    build_local_diagnostic_claim,
    audit_local_instruction_claim,
    require_authenticated_runtime_instruction,
)

record = read_local_observation_instruction(
    prior["source_task_file"],
    prior["source_episode"],
    prior["source_timestep"],
)

claim = build_local_diagnostic_claim(record)
decision = audit_local_instruction_claim(record, claim)

require(
    claim.instruction_sha256 == prior["instruction_sha256"],
    "Day 31 instruction fingerprint mismatch",
)

require(
    claim.observation_sha256 == prior["observation_sha256"],
    "Day 31 observation fingerprint mismatch",
)

require(
    claim.local_binding_sha256 == prior["local_binding_sha256"],
    "Day 31 local binding fingerprint mismatch",
)

require(
    decision.local_instruction_consistent is True
    and decision.local_observation_consistent is True
    and decision.episode_timestep_consistent is True
    and decision.local_binding_consistent is True,
    "Local contract consistency failed",
)

require(
    decision.external_origin_authenticated is False
    and decision.runtime_instruction_authenticated is False
    and decision.reasoning_source_verified is False
    and decision.adapter_conditioning_authorized is False,
    "Diagnostic consistency incorrectly became authorization",
)

print("PASS: real TRAIN instruction loaded")
print("Episode:", claim.episode_id)
print("Timestep:", claim.timestep)
print("Instruction SHA-256:", claim.instruction_sha256)
print("PASS: local claim consistency verified")
print("PASS: runtime instruction remains unauthenticated")


section("4. RUN NEGATIVE INSTRUCTION-PROVENANCE TESTS")

negative_names = []


def reject(name, operation):
    try:
        operation()
    except (TypeError, ValueError, PermissionError):
        pass
    else:
        raise AssertionError(
            "Unsafe claim unexpectedly accepted: " + name
        )

    negative_names.append(name)
    print("PASS:", name)


mutations = [
    ("caller-selected source rejected",
     {"source_class": "caller_supplied_text"}),
    ("offline annotation source rejected",
     {"source_class": "offline_approved_annotation"}),
    ("unverified external source rejected",
     {"source_class": "externally_authenticated_source"}),
    ("self-declared runtime source rejected",
     {"source_class": "current_runtime_instruction"}),
    ("unknown source rejected",
     {"source_class": "unknown_source"}),
    ("nonstring source rejected",
     {"source_class": 1}),
    ("claimed authentication rejected",
     {"claimed_runtime_authenticated": True}),
    ("integer authentication flag rejected",
     {"claimed_runtime_authenticated": 1}),
    ("forged external signature rejected",
     {"external_attestation": "self_signed_proof"}),
    ("empty forged attestation rejected",
     {"external_attestation": ""}),
    ("offline gold labels rejected",
     {"reasoning_labels": [0, 0, 0, 0, 0]}),
    ("empty gold-label object rejected",
     {"reasoning_labels": {}}),
    ("substituted instruction rejected",
     {"instruction": "move the wrong object"}),
    ("instruction suffix rejected",
     {"instruction": claim.instruction + " "}),
    ("instruction prefix rejected",
     {"instruction": "please " + claim.instruction}),
    ("empty instruction rejected",
     {"instruction": ""}),
    ("null instruction rejected",
     {"instruction": None}),
    ("instruction digest substitution rejected",
     {"instruction_sha256": "0" * 64}),
    ("instruction digest case change rejected",
     {"instruction_sha256": claim.instruction_sha256.upper()}),
    ("null instruction digest rejected",
     {"instruction_sha256": None}),
    ("other episode rejected",
     {"episode_id": "demo_999"}),
    ("empty episode rejected",
     {"episode_id": ""}),
    ("nonstring episode rejected",
     {"episode_id": 9}),
    ("stale timestep rejected",
     {"timestep": claim.timestep - 1}),
    ("future timestep rejected",
     {"timestep": claim.timestep + 1}),
    ("boolean timestep rejected",
     {"timestep": True}),
    ("null timestep rejected",
     {"timestep": None}),
    ("other observation digest rejected",
     {"observation_sha256": "0" * 64}),
    ("nonstring observation digest rejected",
     {"observation_sha256": None}),
    ("other local binding rejected",
     {"local_binding_sha256": "0" * 64}),
    ("nonstring local binding rejected",
     {"local_binding_sha256": None}),
]

for name, changes in mutations:
    altered = replace(claim, **changes)

    reject(
        name,
        lambda altered=altered:
            audit_local_instruction_claim(record, altered),
    )

reject(
    "dictionary claim rejected",
    lambda: audit_local_instruction_claim(
        record,
        dict(claim.__dict__),
    ),
)

reject(
    "invalid record rejected",
    lambda: audit_local_instruction_claim({}, claim),
)

reject(
    "valid local claim cannot authorize runtime instruction",
    lambda: require_authenticated_runtime_instruction(
        record,
        claim,
    ),
)

print(
    "PASS: provenance negative tests:",
    len(negative_names),
)


section("5. VERIFY EXISTING ADAPTER AUTHORIZATION REGRESSION")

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

torch.manual_seed(3102)

projection = torch.nn.Linear(8, 64)
adapter = ReasoningStateAdapter(
    vocab_sizes=(5, 4, 5, 6, 5),
    hidden_size=64,
)

projection.eval().requires_grad_(False)
adapter.eval().requires_grad_(False)

state = torch.zeros(1, 8)
reasoning_ids = torch.zeros(1, 5, dtype=torch.long)

batch = {
    "observation.images.image": torch.zeros(1, 3, 8, 8),
    "observation.images.image2": torch.zeros(1, 3, 8, 8),
    "observation.state": state,
    "task": [claim.instruction],
}

stamps = TemporalProvenanceBoundary.make_untrusted_claims(
    batch,
    episode_id=claim.episode_id,
    timestep=claim.timestep,
)

before_projection = [
    value.detach().clone()
    for value in projection.parameters()
]

before_adapter = [
    value.detach().clone()
    for value in adapter.parameters()
]

hooks_before = len(projection._forward_hooks)

with torch.inference_mode():
    output_before = projection(state).detach().clone()


def direct_attempt():
    with inject_reasoning_at_state_projection(
        projection, adapter, reasoning_ids
    ):
        raise AssertionError("Direct adapter injection entered")


def inference_attempt():
    with guarded_inference_adapter_injection(
        projection, adapter, batch,
        reasoning_ids=reasoning_ids,
    ):
        raise AssertionError("Inference adapter injection entered")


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
        raise AssertionError("Temporal adapter injection entered")


with patch.object(
    projection,
    "register_forward_hook",
    side_effect=AssertionError(
        "Reviewed interface attempted unauthorized hook registration"
    ),
) as hook_spy:
    reject(
        "historical adapter remains denied",
        direct_attempt,
    )
    reject(
        "inference adapter remains denied",
        inference_attempt,
    )
    reject(
        "temporal adapter remains denied",
        temporal_attempt,
    )

    require(
        hook_spy.call_count == 0,
        "Unexpected forward-hook registration attempt",
    )

with torch.inference_mode():
    output_after = projection(state).detach().clone()

require(
    torch.equal(output_before, output_after),
    "Projection output unexpectedly changed",
)

require(
    len(projection._forward_hooks) == hooks_before,
    "Unexpected projection hooks",
)

for before, after in zip(
    before_projection,
    projection.parameters(),
):
    require(
        torch.equal(before, after.detach()),
        "Projection parameter changed",
    )

for before, after in zip(
    before_adapter,
    adapter.parameters(),
):
    require(
        torch.equal(before, after.detach()),
        "Adapter parameter changed",
    )

require(
    all(
        p.grad is None
        for p in (
            list(projection.parameters())
            + list(adapter.parameters())
        )
    ),
    "Unexpected parameter gradients",
)

print("PASS: three adapter authorization regression tests")
print("PASS: zero unauthorized hook-registration attempts")
print("PASS: model parameters and output unchanged")


section("6. VERIFY FINAL NEGATIVE TEST COUNT")

require(
    len(negative_names) >= 35,
    "Insufficient negative-test coverage",
)

require(
    len(negative_names) == len(set(negative_names)),
    "Duplicate negative-test identities",
)

print("PASS: total negative tests:", len(negative_names))
print("PASS: independent runtime authentication not claimed")
print("PASS: gold reasoning labels remain unauthorized")


section("7. VERIFY RESEARCH RESTRICTIONS")

print("Independent dataset acquisition: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer created: NO")
print("Optimizer steps: ZERO")
print("Learned training: NOT PERFORMED")


section("8. SAVE BLOCK 2 EXPERIMENT EVIDENCE")

report = {
    "research_day": 31,
    "block": 2,
    "execution_recorded_at":
        datetime.now().astimezone().isoformat(),
    "baseline_commit": BASELINE,
    "status": "LOCAL_RUNTIME_PROVENANCE_CONTRACT_TESTS_PASSED",
    "source_kind": "local_libero_hdf5_diagnostic",
    "source_episode": claim.episode_id,
    "source_timestep": claim.timestep,
    "instruction_sha256": claim.instruction_sha256,
    "observation_sha256": claim.observation_sha256,
    "local_binding_sha256": claim.local_binding_sha256,
    "local_instruction_consistency_verified": True,
    "local_observation_consistency_verified": True,
    "episode_timestep_claim_consistency_verified": True,
    "local_binding_consistency_verified": True,
    "negative_tests_passed": len(negative_names),
    "negative_test_names": negative_names,
    "adapter_guard_regression_tests": 3,
    "tested_forward_hook_registration_attempts": 0,
    "tested_parameter_integrity_preserved": True,
    "tested_projection_output_unchanged": True,
    "diagnostic_only_contract": True,
    "untrusted_source_promotion_rejected": True,
    "offline_reasoning_labels_rejected": True,
    "independent_dataset_authenticated": False,
    "external_instruction_origin_authenticated": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_enforcement_verified": False,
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

path = ROOT / REPORT

path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

require(
    status() == {
        "?? " + SCRIPT,
        "?? " + MODULE,
        "?? " + REPORT,
    },
    "Unexpected working-tree changes after experiment",
)

print("PASS: Block 2 experimental evidence saved")
print("Negative tests:", len(negative_names))
print("Adapter authorization regression tests: 3")
print("Training readiness: FALSE")
print("Block 2: TESTED; GIT CLOSURE PENDING")

section("DAY 31 BLOCK 2 PROVENANCE CONTRACT TEST COMPLETE")
