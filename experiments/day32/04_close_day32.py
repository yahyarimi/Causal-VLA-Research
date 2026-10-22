"""Day 32 Block 4: final instruction-acquisition research closure.

Consolidates the Day 32 acquisition audit, diagnostic contract,
and CUDA negative-path evidence.

Creates final research reports and pushes the approved artifacts.

No model inference, adapter injection, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "6a1dbce"

SCRIPT = "experiments/day32/04_close_day32.py"
EVIDENCE = "outputs/day32/04_final_gate_review.json"
NOTE = "notes/day32_block4_final_research_closure.md"

SOURCE_EVIDENCE = {
    "day31_final":
        "outputs/day31/04_final_gate_review.json",
    "day31_cuda":
        "outputs/day31/03_cuda_instruction_provenance.json",
    "day32_block1":
        "outputs/day32/01_instruction_acquisition_audit.json",
    "day32_block2":
        "outputs/day32/02_instruction_acquisition_contract.json",
    "day32_block3":
        "outputs/day32/03_cuda_instruction_acquisition.json",
}

CONTRACT = (
    "src/reasoning/instruction_acquisition_evidence.py"
)

LOCAL_PROVENANCE = (
    "src/reasoning/runtime_instruction_provenance.py"
)

ADAPTER_AUTHORIZATION = (
    "src/reasoning/adapter_authorization.py"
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
    # Do not strip Git porcelain output: leading spaces matter.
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


def run_git(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
    )


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Missing or invalid research evidence: " + relative,
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def file_sha256(relative):
    digest = sha256()

    with (ROOT / relative).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def write_new(relative, content):
    path = ROOT / relative

    require(
        not path.exists() and not path.is_symlink(),
        "Refusing to overwrite research artifact: " + relative,
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation guarantees existing reports are preserved.
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content.rstrip("\n") + "\n")


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 32 BLOCK 4 — FINAL RESEARCH CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 closing commit",
)

require(
    git("branch", "--show-current") == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Repository is not synchronized",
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
    git("config", "user.email") ==
    "yahyarimi01@gmail.com",
    "Unexpected Git author identity",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Block 3 baseline verified")
print("PASS: repository synchronized")
print("PASS: expected Git author identity")
print("PASS: only Block 4 script is untracked")


section("1. LOAD DAY 31 AND DAY 32 EVIDENCE")

data = {
    name: load_json(relative)
    for name, relative in SOURCE_EVIDENCE.items()
}

day31 = data["day31_final"]
day31_cuda = data["day31_cuda"]

b1 = data["day32_block1"]
b2 = data["day32_block2"]
b3 = data["day32_block3"]

require(
    day31["status"] == "DAY31_EVIDENCE_REVIEW_PASSED",
    "Day 31 not fully closed",
)

require(
    day31["total_negative_tests_passed"] == 81,
    "Day 31 test evidence mismatch",
)

require(
    day31_cuda["status"] ==
    "CUDA_INSTRUCTION_PROVENANCE_TESTS_PASSED",
    "Day 31 CUDA reference incomplete",
)

expected_blocks = (
    (
        1,
        b1,
        "a94ce4a",
        "INSTRUCTION_ACQUISITION_EVIDENCE_AUDIT_PASSED",
    ),
    (
        2,
        b2,
        "bc9d59b",
        "FAIL_CLOSED_ACQUISITION_CONTRACT_TESTS_PASSED",
    ),
    (
        3,
        b3,
        "2f05f30",
        "CUDA_ACQUISITION_BOUNDARY_TESTS_PASSED",
    ),
)

for number, record, baseline, expected_status in expected_blocks:
    require(
        record["research_day"] == 32
        and record["block"] == number,
        f"Incorrect Block {number} identity",
    )

    require(
        record["baseline_commit"] == baseline,
        f"Block {number} baseline mismatch",
    )

    require(
        record["status"] == expected_status,
        f"Block {number} evidence incomplete",
    )

    timestamp = datetime.fromisoformat(
        record["execution_recorded_at"]
    )

    require(
        timestamp.tzinfo is not None,
        f"Block {number} timestamp lacks timezone",
    )

    print(f"PASS: Block {number} evidence verified")

print("PASS: Day 31 final research reference verified")


section("2. VERIFY BLOCK 1 SOURCE AUDIT")

require(
    b1["tracked_python_files_inspected"] == 231,
    "Block 1 source inventory mismatch",
)

require(
    b1["source_parse_failures"] == [],
    "Source parsing failures recorded",
)

require(
    b1["inventory_proves_absence_of_other_pathways"]
    is False,
    "Unsupported source completeness claim",
)

require(
    len(b1["trust_classifications"]) == 7,
    "Expected seven acquisition classifications",
)

require(
    all(
        item["independently_authenticated"] is False
        for item in b1["trust_classifications"]
    ),
    "Unverified source promoted to trusted",
)

for category in (
    "authentication_and_signature_terms",
    "replay_and_session_terms",
    "external_acquisition_terms",
):
    require(
        b1["source_indicator_counts"].get(category, 0) == 0,
        "Unexpected prior indicator result: " + category,
    )

require(
    b1["external_acquisition_imports"] == [],
    "Unexpected acquisition import evidence",
)

require(
    len(b1["future_contract_requirements"]) == 10,
    "Expected ten documented contract requirements",
)

print("PASS: 231 tracked Python files inspected")
print("PASS: zero parsing failures")
print("PASS: seven acquisition evidence classifications")
print("PASS: ten contract requirements documented")
print("PASS: indicator inventory not treated as exhaustive proof")


section("3. VERIFY BLOCK 2 ACQUISITION CONTRACT")

require(
    b2["diagnostic_acquisition_contract_implemented"]
    is True,
    "Diagnostic acquisition contract incomplete",
)

for field in (
    "local_instruction_consistency_verified",
    "local_observation_consistency_verified",
    "local_binding_consistency_verified",
    "caller_supplied_trust_assertions_rejected",
    "offline_gold_reasoning_rejected",
    "tested_projection_output_unchanged",
    "tested_projection_parameters_unchanged",
    "tested_adapter_parameters_unchanged",
):
    require(
        b2[field] is True,
        "Missing Block 2 verification: " + field,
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
    "Expected 55 Block 2 negative tests",
)

require(
    len(b2["acquisition_negative_test_names"]) == 51
    and len(set(b2["acquisition_negative_test_names"])) == 51,
    "Block 2 acquisition test inventory incomplete",
)

require(
    len(b2["adapter_regression_test_names"]) == 4
    and len(set(b2["adapter_regression_test_names"])) == 4,
    "Block 2 adapter test inventory incomplete",
)

require(
    b2["tested_forward_hook_registration_attempts"] == 0,
    "Block 2 unauthorized hook attempt",
)

print("PASS: diagnostic acquisition contract verified")
print("PASS: 51 acquisition negative tests")
print("PASS: 4 adapter regression tests")
print("PASS: 55 total Block 2 negative tests")
print("PASS: no tested hook-registration attempts")


section("4. VERIFY BLOCK 3 CUDA EVIDENCE")

require(
    b3["compute_device"] == "cuda",
    "CUDA execution not verified",
)

gpu = b3["gpu_details"]

require(
    "RTX 3050" in gpu["name"],
    "Unexpected CUDA GPU",
)

require(
    gpu["total_mib"] > 0,
    "Invalid GPU capacity",
)

require(
    b3["source_kind"] ==
    "descriptor_bound_local_libero_hdf5",
    "Unexpected dataset source",
)

for field in (
    "real_libero_train_observations_used",
    "fresh_hdf5_tensor_continuity_verified",
    "cuda_tensor_transfer_values_preserved",
    "local_instruction_consistency_verified",
    "local_observation_consistency_verified",
    "diagnostic_only_acquisition_contract",
):
    require(
        b3[field] is True,
        "Missing Block 3 verification: " + field,
    )

require(
    b3["acquisition_negative_tests_passed"] == 55,
    "Expected 55 CUDA acquisition negative tests",
)

require(
    b3["cuda_adapter_negative_tests_passed"] == 19,
    "Expected 19 CUDA adapter negative tests",
)

require(
    b3["total_negative_tests_passed"] == 74,
    "Expected 74 Block 3 negative tests",
)

require(
    b3["independent_fallback_tests_included"] == 3,
    "Fallback test evidence incomplete",
)

require(
    len(b3["acquisition_negative_test_names"]) == 55
    and len(set(b3["acquisition_negative_test_names"])) == 55,
    "Block 3 acquisition test inventory incomplete",
)

require(
    len(b3["cuda_adapter_negative_test_names"]) == 19
    and len(set(b3["cuda_adapter_negative_test_names"])) == 19,
    "Block 3 adapter test inventory incomplete",
)

require(
    set(b3["reviewed_adapter_interfaces"]) == {
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    },
    "Adapter interface inventory incomplete",
)

print("PASS: CUDA execution on", gpu["name"])
print("PASS: real LIBERO tensor continuity")
print("PASS: 55 CUDA acquisition negative tests")
print("PASS: 19 CUDA adapter negative tests")
print("PASS: 3 fallback tests included in the 19")
print("PASS: 74 total Block 3 negative tests")


section("5. VERIFY REAL LIBERO SOURCE CONTINUITY")

require(
    b2["source_episode"] ==
    b3["source_episode"] ==
    day31_cuda["source_episode"] ==
    "demo_0",
    "Episode identity mismatch",
)

require(
    b2["source_timestep"] ==
    b3["source_timestep"] ==
    day31_cuda["source_timestep"] ==
    19,
    "Timestep mismatch",
)

for field in (
    "instruction_sha256",
    "observation_sha256",
    "local_binding_sha256",
):
    require(
        b2[field] == b3[field] == day31_cuda[field],
        "Cross-day source fingerprint mismatch: " + field,
    )

require(
    b3["policy_tensor_sha256"] ==
    day31_cuda["policy_tensor_sha256"],
    "Policy tensor fingerprint mismatch",
)

print("PASS: LIBERO-Spatial TRAIN episode demo_0")
print("PASS: timestep 19")
print("PASS: instruction fingerprint continuity")
print("PASS: observation fingerprint continuity")
print("PASS: local binding fingerprint continuity")
print("PASS: policy tensor fingerprint continuity")

print(
    "NOTE: local fingerprint agreement does not "
    "authenticate an external instruction issuer"
)


section("6. VERIFY CUDA PARAMETER AND HOOK INTEGRITY")

require(
    b3["tested_forward_hook_registration_attempts"] == 0,
    "Unauthorized hook-registration attempts recorded",
)

require(
    b3["unexpected_forward_hooks"] == 0,
    "Unexpected forward hooks recorded",
)

for field in (
    "tested_projection_output_unchanged",
    "tested_projection_parameters_unchanged",
    "tested_adapter_parameters_unchanged",
    "parameter_gradients_absent",
):
    require(
        b3[field] is True,
        "Incomplete CUDA integrity evidence: " + field,
    )

print("PASS: zero tested CUDA hook-registration attempts")
print("PASS: CUDA projection output unchanged")
print("PASS: projection parameters unchanged")
print("PASS: adapter parameters unchanged")
print("PASS: no unexpected parameter gradients")


section("7. VERIFY IMPLEMENTATION INTEGRITY")

for relative in (
    CONTRACT,
    LOCAL_PROVENANCE,
    ADAPTER_AUTHORIZATION,
):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Required source missing: " + relative,
    )

    ast.parse(path.read_text(encoding="utf-8"))

    print("PASS: Python source parses:", relative)

for relative, expected_hash in b1["source_sha256"].items():
    require(
        file_sha256(relative) == expected_hash,
        "Day 32 source audit fingerprint changed: " + relative,
    )

for relative in (
    LOCAL_PROVENANCE,
    ADAPTER_AUTHORIZATION,
):
    require(
        file_sha256(relative) ==
        day31["implementation_sha256"][relative],
        "Day 31 source fingerprint changed: " + relative,
    )

contract_source = (
    ROOT / CONTRACT
).read_text(encoding="utf-8")

contract_tree = ast.parse(contract_source)

interfaces = {
    node.name: node
    for node in contract_tree.body
    if isinstance(
        node,
        (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
    )
}

required_interfaces = {
    "InstructionAcquisitionClaim",
    "AcquisitionEvidenceDecision",
    "build_untrusted_local_acquisition_claim",
    "audit_untrusted_acquisition_claim",
    "require_authenticated_instruction_acquisition",
}

require(
    required_interfaces.issubset(interfaces),
    "Acquisition contract interfaces incomplete",
)

auth_function = interfaces[
    "require_authenticated_instruction_acquisition"
]

require(
    any(
        isinstance(node, ast.Raise)
        for node in ast.walk(auth_function)
    ),
    "Acquisition authorization denial missing",
)

require(
    "Authenticated instruction acquisition denied:"
    in contract_source,
    "Fail-closed acquisition message missing",
)

print("PASS: Day 31 source integrity retained")
print("PASS: Block 1 audited sources unchanged")
print("PASS: acquisition contract interfaces retained")
print("PASS: explicit runtime acquisition denial retained")


section("8. VERIFY SCIENTIFIC RESTRICTIONS")

for number, record in (
    (1, b1),
    (2, b2),
    (3, b3),
):
    require(
        record["training_readiness"] is False,
        f"Block {number}: training prematurely authorized",
    )

    require(
        record["training_performed"] is False,
        f"Block {number}: training incorrectly claimed",
    )

    require(
        record["optimizer_steps"] == 0,
        f"Block {number}: optimizer steps recorded",
    )

    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            f"Block {number}: {gate} unexpectedly promoted",
        )

for field in (
    "actual_cryptographic_verification_performed",
    "persistent_replay_cache_tested",
    "external_issuer_authenticated",
    "independent_trust_anchor_verified",
    "trusted_session_binding_verified",
    "trusted_freshness_verified",
    "trusted_replay_protection_verified",
    "runtime_instruction_authenticated",
    "non_oracle_reasoning_generator_verified",
    "global_adapter_enforcement_verified",
    "full_smolvla_integration_verified",
    "adapter_conditioning_authorized",
    "full_smolvla_loaded",
    "optimizer_created",
    "training_performed",
    "training_readiness",
):
    require(
        b3[field] is False,
        "Unsupported scientific claim: " + field,
    )

print("PASS: independent issuer authentication UNVERIFIED")
print("PASS: independently managed trust anchor UNVERIFIED")
print("PASS: trusted runtime session binding UNVERIFIED")
print("PASS: trusted freshness and replay protection UNVERIFIED")
print("PASS: runtime instruction authenticity UNVERIFIED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: global adapter enforcement UNVERIFIED")
print("PASS: full SmolVLA integration UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("9. VERIFY FINAL TEST TOTALS")

cpu_tests = b2["total_negative_tests_passed"]
cuda_tests = b3["total_negative_tests_passed"]

total_tests = cpu_tests + cuda_tests

require(
    cpu_tests == 55
    and cuda_tests == 74
    and total_tests == 129,
    "Final Day 32 negative-test totals inconsistent",
)

print("PASS: CPU negative tests:", cpu_tests)
print("PASS: CUDA negative tests:", cuda_tests)
print("PASS: total Day 32 negative tests:", total_tests)
print(
    "NOTE: total is a count of passing test cases, "
    "not distinct security guarantees"
)


section("10. DETERMINE DAILY REPORT PATHS")

experiment_time = datetime.fromisoformat(
    b3["execution_recorded_at"]
)

report_date = experiment_time.date().isoformat()

closure_time = datetime.now().astimezone().isoformat()

DAILY = f"reports/daily/{report_date}_day32.md"

PROGRESS = (
    f"reports/daily/{report_date}_day32_progress.md"
)

ARTIFACTS = {
    SCRIPT,
    EVIDENCE,
    NOTE,
    DAILY,
    PROGRESS,
}

for relative in ARTIFACTS - {SCRIPT}:
    require(
        not (ROOT / relative).exists(),
        "Refusing to overwrite: " + relative,
    )

print("Research reporting date:", report_date)
print("Closure execution:", closure_time)
print("Daily report:", DAILY)
print("Advisor summary:", PROGRESS)
print("PASS: prior daily reports will be preserved")


section("11. CREATE FINAL RESEARCH GATE EVIDENCE")

remaining_requirements = [
    "Identify an independently operated instruction source",
    "Establish issuer identity and independently managed trust anchors",
    "Define authenticated runtime episode/session association",
    "Implement and independently verify instruction freshness",
    "Implement persistent replay protection if required",
    "Verify authentic instruction-to-observation association",
    "Establish a non-oracle inference-time reasoning generator",
    "Review untested adapter injection and dynamic code pathways",
    "Verify full SmolVLA inference integration",
    "Evaluate task performance and reasoning-action faithfulness",
    "Independently complete G5/G6/G7 requirements",
]

final = {
    "research_day": 32,
    "reporting_date": report_date,
    "closure_execution_recorded_at": closure_time,
    "starting_commit": BASELINE,
    "status": "DAY32_EVIDENCE_REVIEW_PASSED",
    "completed_blocks": [1, 2, 3, 4],
    "block_commits": {
        "block1": "bc9d59b",
        "block2": "2f05f30",
        "block3": "6a1dbce",
    },
    "research_focus":
        "instruction_acquisition_evidence_requirements",
    "tracked_python_files_inspected":
        b1["tracked_python_files_inspected"],
    "source_parse_failures": 0,
    "acquisition_classifications_reviewed": 7,
    "diagnostic_acquisition_contract_implemented": True,
    "reviewed_adapter_interfaces": [
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    ],
    "block2_acquisition_negative_tests_passed": 51,
    "block2_adapter_regression_tests_passed": 4,
    "block2_total_negative_tests_passed": 55,
    "block3_acquisition_negative_tests_passed": 55,
    "block3_cuda_adapter_negative_tests_passed": 19,
    "block3_total_negative_tests_passed": 74,
    "total_negative_tests_passed": 129,
    "block3_fallback_tests_included": 3,
    "cuda_device": gpu["name"],
    "real_libero_train_observations_used": True,
    "local_instruction_consistency_verified": True,
    "local_observation_consistency_verified": True,
    "fresh_hdf5_tensor_continuity_verified": True,
    "cuda_tensor_transfer_values_preserved": True,
    "tested_cuda_forward_hook_registration_attempts": 0,
    "tested_projection_output_unchanged": True,
    "tested_projection_parameters_unchanged": True,
    "tested_adapter_parameters_unchanged": True,
    "tested_parameter_gradients_absent": True,
    "original_dataset_authenticated": False,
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
    "full_smolvla_loaded_in_day32": False,
    "optimizer_created": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "gates": {
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
    "remaining_requirements": remaining_requirements,
    "source_evidence_sha256": {
        name: file_sha256(relative)
        for name, relative in SOURCE_EVIDENCE.items()
    },
    "implementation_sha256": {
        relative: file_sha256(relative)
        for relative in (
            CONTRACT,
            LOCAL_PROVENANCE,
            ADAPTER_AUTHORIZATION,
        )
    },
}

write_new(
    EVIDENCE,
    json.dumps(final, indent=2),
)

print("PASS: final Day 32 gate review JSON saved")


section("12. CREATE DETAILED DAILY RESEARCH REPORT")

daily = f"""# Day 32 — MSc Thesis Research Report

**Reporting date:** {report_date}

**Final closure executed:** {closure_time}

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## 1. Research Objective

Investigate the requirements for trusted task-instruction
acquisition in the LIBERO-based VLA research pipeline.

Develop a fail-closed acquisition-evidence contract and
test unsupported instruction-origin, session, signature,
freshness, and replay assertions.

The study distinguishes local observation–instruction
consistency from genuine runtime authentication.

## 2. Starting Research State

Day 31 completed a diagnostic instruction-provenance
contract and recorded 81 passing negative tests.

However, independent instruction origin, a verified
non-oracle reasoning generator, full SmolVLA integration,
and adapter-conditioning authorization remained unverified.

Day 32 began from Git commit `a94ce4a`.

## 3. Block 1 — Instruction Acquisition Audit

**Git commit:** `bc9d59b`

Inspected **{b1['tracked_python_files_inspected']}**
tracked Python files.

- Source parsing failures: **0**
- Acquisition evidence classifications: **7**
- Documented future contract requirements: **10**

Reviewed source interfaces for:

- Local HDF5 instruction metadata.
- Diagnostic provenance checks.
- Authentication-related source indicators.
- Session and replay-related indicators.
- Potential external instruction acquisition interfaces.
- Central adapter authorization.

The selected keyword and import inventory contained
no matching external authentication, session/replay,
or acquisition import indicators.

**Important limitation:** This inventory does not
prove that all possible external pathways or
dependencies have been exhaustively reviewed.

### Block 1 Finding

Existing evidence supports local HDF5 instruction
consistency, but not independent issuer identity,
trusted session binding, or authenticated freshness.

## 4. Block 2 — Acquisition Evidence Contract

**Git commit:** `2f05f30`

Implemented:

`{CONTRACT}`

The module provides:

- `InstructionAcquisitionClaim`
- `AcquisitionEvidenceDecision`
- `build_untrusted_local_acquisition_claim`
- `audit_untrusted_acquisition_claim`
- `require_authenticated_instruction_acquisition`

The contract rejects unsupported assertions involving:

- Instruction issuer identity.
- Runtime session identity.
- Caller-supplied verification keys.
- Caller-supplied signatures.
- Nonces and issuance/expiry timestamps.
- Claimed authentication algorithms.
- Caller-declared authentication.
- Claimed freshness and replay protection.
- Offline gold reasoning labels.
- Substituted local instruction records.

A valid local record can produce a diagnostic
consistency result only.

### Block 2 Experimental Results

- **51 acquisition negative tests passed.**
- **4 CPU adapter regression tests passed.**
- **55 total Block 2 negative tests passed.**

The tested projection output and parameters
remained unchanged.

No tested unauthorized forward-hook registration
attempts occurred.

## 5. Block 3 — CUDA Acquisition Verification

**Git commit:** `6a1dbce`

GPU: **{gpu['name']}**

The experiment reopened a real LIBERO-Spatial
TRAIN observation using the local descriptor-bound
HDF5 source.

- Episode: **{b3['source_episode']}**
- Timestep: **{b3['source_timestep']}**

The two camera observations and robot-state tensor
were transferred to CUDA.

The transfer preserved recorded observation values.

### Acquisition Tests

**55 acquisition negative tests passed.**

The tests rejected unsupported issuer identities,
cross-session claims, public keys, signatures,
nonce assertions, timestamps, instruction
substitutions, cross-episode identities and
modified source fingerprints.

### CUDA Adapter Tests

**19 adapter negative tests passed.**

Three independent denial-fallback tests were
included within these 19 tests.

The tested interfaces remained fail-closed.

### CUDA Integrity

- Zero tested forward-hook registration attempts.
- Projection output unchanged.
- Projection parameters unchanged.
- Adapter parameters unchanged.
- No unexpected parameter gradients.
- No unexpected forward hooks.

**Total Block 3 negative tests: 74 passed.**

## 6. Block 4 — Final Gate Review

Verified recorded evidence from Blocks 1–3.

Confirmed:

- Cross-block instruction fingerprint consistency.
- Observation fingerprint continuity.
- Local observation–instruction binding continuity.
- Day 31-to-Day 32 policy tensor continuity.
- Preservation of fail-closed acquisition authorization.
- Preservation of adapter authorization restrictions.

Prepared the daily report, advisor progress summary,
final research note and structured gate evidence.

## 7. Day 32 Results Summary

| Research measurement | Result |
|---|---|
| Python files inspected | {b1['tracked_python_files_inspected']} |
| Source parsing failures | 0 |
| Acquisition evidence categories reviewed | 7 |
| Block 2 acquisition tests | 51 passed |
| Block 2 adapter regression tests | 4 passed |
| Block 3 acquisition tests | 55 passed |
| Block 3 CUDA adapter tests | 19 passed |
| Total negative tests | 129 passed |
| Tested CUDA hook-registration attempts | 0 |
| Tested CUDA parameter integrity | Preserved |
| Runtime instruction authentication | UNVERIFIED |
| Trusted replay protection | UNVERIFIED |
| Global adapter enforcement | UNVERIFIED |
| Training readiness | FALSE |
| Optimizer steps | 0 |

The 129 tests are recorded passing negative test
cases, not 129 distinct security guarantees.

## 8. Main Scientific Contribution

Day 32 extends the local provenance contract
with explicit instruction-acquisition evidence fields.

It prevents caller-controlled origin, signature,
session and freshness assertions from being
accepted as independently authenticated commands
within the tested interfaces.

This supports a clearer trust boundary between
diagnostic dataset records and potential future
runtime instruction sources.

## 9. Scientific Limitations

The current implementation does not provide
successful cryptographic issuer verification.

It does not maintain an independently operated
trust-anchor store or authenticated live session.

No persistent anti-replay cache was exercised.

Rejecting self-attested nonce or replay fields
does not demonstrate actual anti-replay protection.

The tests do not establish process-wide protection
against arbitrary PyTorch hooks, monkey-patching
or dynamic code replacement.

No full SmolVLA model inference integration was
verified during Day 32.

No robotic task-success improvement or causal
reasoning–action faithfulness improvement was
measured.

No learned training or optimizer steps occurred.

## 10. Remaining Research Priorities

1. Establish an actual instruction-acquisition source
   and determine its trust assumptions.
2. Independently authenticate issuer identity if required.
3. Implement and verify trustworthy session association.
4. Establish freshness and anti-replay behavior where needed.
5. Develop and test a non-oracle reasoning generator.
6. Evaluate complete SmolVLA inference integration.
7. Measure policy performance and reasoning–action faithfulness.
8. Complete the independent G5/G6/G7 requirements.

## 11. Final Gate Decision

- Local diagnostic consistency:
  **VERIFIED IN TESTED SCOPE**
- Acquisition negative-path tests:
  **PASSED IN TESTED SCOPE**
- Independent issuer authentication: **UNVERIFIED**
- Trusted session binding: **UNVERIFIED**
- Trusted replay protection: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Full SmolVLA integration: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## 12. Git History

- Block 1: `bc9d59b`
- Block 2: `2f05f30`
- Block 3: `6a1dbce`
- Block 4: Final closure commit containing this report.
"""

write_new(DAILY, daily)

print("PASS: detailed daily research report saved")


section("13. CREATE ADVISOR PROGRESS SUMMARY")

progress = f"""# MSc Thesis Advisor Progress Summary — Day 32

**Reporting date:** {report_date}

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Research Objective

Investigate instruction-acquisition evidence and
strengthen the trust boundary for task instructions
in the LIBERO-based VLA pipeline.

## Work Completed

Audited {b1['tracked_python_files_inspected']} tracked
Python files and assessed instruction-source,
authentication, session and replay-related evidence.

Implemented a fail-closed instruction-acquisition
contract that reuses the existing local
instruction-provenance boundary.

The contract rejects unsupported issuer,
signature, session, nonce, freshness and
replay assertions.

It also rejects offline gold reasoning inputs.

## Experimental Results

- 51 CPU acquisition negative tests passed.
- 4 CPU adapter regression tests passed.
- 55 CUDA acquisition negative tests passed.
- 19 CUDA adapter negative tests passed.
- **129 total Day 32 negative tests passed.**

Real LIBERO TRAIN observations were transferred
to CUDA without changing their recorded values.

No tested unauthorized forward-hook registration
attempts occurred.

The tested projection and adapter parameters
remained unchanged.

## Research Significance

The new contract prevents untrusted caller-provided
instruction-acquisition assertions from being
mistaken for runtime authentication evidence
in the reviewed interfaces.

## Current Limitations

No external issuer or trust anchor has been
independently authenticated.

No persistent anti-replay cache was verified.

Runtime instruction authenticity remains unverified.

A validated non-oracle reasoning generator,
full SmolVLA integration and actual policy
performance evaluation remain outstanding.

The research has not yet demonstrated improved
causal reasoning–action faithfulness.

## Recommended Next Direction

Prioritize an executable non-oracle reasoning
source and full inference-path feasibility study,
while retaining the fail-closed acquisition and
adapter boundaries.

Investigate external authentication further only
where an actual trusted runtime instruction
source and relevant threat model exist.

## Research Gates

- Independent instruction origin: **UNVERIFIED**
- Trusted replay protection: **UNVERIFIED**
- Runtime instruction authentication: **UNVERIFIED**
- G5/G6/G7: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**
"""

write_new(PROGRESS, progress)

print("PASS: advisor progress summary saved")


section("14. CREATE BLOCK 4 RESEARCH NOTE")

closure_note = f"""# Day 32 Block 4 — Final Research Closure

**Reporting date:** {report_date}

**Closure executed:** {closure_time}

**Starting Git commit:** `{BASELINE}`

## Evidence Reviewed

- Block 1 instruction-acquisition source audit.
- Block 2 diagnostic acquisition contract.
- Block 3 CUDA acquisition and adapter isolation.
- Day 31 instruction-provenance and CUDA references.

## Final Results

- {b1['tracked_python_files_inspected']} Python files inspected.
- Seven instruction acquisition evidence classifications.
- 51 CPU acquisition negative tests passed.
- Four CPU adapter regression tests passed.
- 55 CUDA acquisition negative tests passed.
- 19 CUDA adapter negative tests passed.
- **129 total Day 32 negative tests passed.**
- Three independent fallback tests included above.
- Local LIBERO observation/tensor continuity retained.
- Zero tested CUDA hook-registration attempts.
- Tested CUDA projection and adapter integrity preserved.

## Main Research Finding

Untrusted issuer, signature, session, nonce,
timestamp and replay assertions can be rejected
without falsely authenticating the instruction.

Local HDF5 consistency remains distinct from
genuine trusted instruction acquisition.

## Scientific Limitations

There is no demonstrated external cryptographic
issuer verification, independently operated trust
anchor, authenticated live session or verified
persistent anti-replay cache.

The tested protections are not process-wide
guarantees against arbitrary adapter hooks
or dynamic code replacement.

No full SmolVLA inference integration,
robot policy improvement or learned training
was demonstrated during Day 32.

## Final Gate Decision

- Local diagnostic consistency: **TESTED**
- Acquisition negative paths: **TESTED**
- Original dataset authenticity: **UNVERIFIED**
- External issuer authentication: **UNVERIFIED**
- Trusted runtime session binding: **UNVERIFIED**
- Trusted replay protection: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Full SmolVLA integration: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Final Artifacts

- `{EVIDENCE}`
- `{DAILY}`
- `{PROGRESS}`

## Next Research Direction

Return toward the central thesis objective:
establish a non-oracle inference-time reasoning
source and determine which full SmolVLA
integration experiments are feasible without
prematurely enabling adapter conditioning.
"""

write_new(NOTE, closure_note)

print("PASS: final research closure note saved")


section("15. VERIFY EXACTLY FIVE RESEARCH ARTIFACTS")

expected_status = {
    "?? " + relative
    for relative in ARTIFACTS
}

require(
    git_status() == expected_status,
    "Unexpected working-tree changes: "
    + repr(sorted(git_status())),
)

for relative in sorted(ARTIFACTS):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Missing or invalid research artifact: " + relative,
    )

    if path.suffix == ".md":
        content = path.read_text(encoding="utf-8")

        require(
            "UNVERIFIED" in content,
            "Research limitations missing: " + relative,
        )

        require(
            "ZERO" in content,
            "Training restrictions missing: " + relative,
        )

    print("PASS:", relative)

print("PASS: exactly five Block 4 artifacts verified")
print("PASS: prior daily reports preserved")
print("PASS: no unrelated repository modifications")


section("16. STAGE AND VALIDATE")

run_git(
    "add",
    "--",
    *sorted(ARTIFACTS),
)

staged = set(
    git(
        "diff",
        "--cached",
        "--name-only",
    ).splitlines()
)

require(
    staged == ARTIFACTS,
    "Staged artifact allowlist mismatch",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly five research artifacts staged")
print("PASS: Git whitespace validation")


section("17. COMMIT FINAL DAY 32 RESEARCH")

run_git(
    "commit",
    "-m",
    "Day 32 Block 4: finalize instruction acquisition research",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Day 32 final research closure committed")
print("Commit:", commit)


section("18. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization failed",
)

require(
    not git_status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 32 — FINAL RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: CLOSED")

print("Final Git commit:", commit)
print("Daily research report: SAVED")
print("Advisor progress summary: SAVED")
print("Final gate review: SAVED")

print(
    "Tracked Python source files inspected:",
    b1["tracked_python_files_inspected"],
)

print("CPU negative tests: 55 PASSED")
print("CUDA negative tests: 74 PASSED")
print("Total Day 32 negative tests: 129 PASSED")
print("Tested CUDA hook-registration attempts: ZERO")

print("Original dataset authenticity: UNVERIFIED")
print("External issuer authentication: UNVERIFIED")
print("Trusted runtime session binding: UNVERIFIED")
print("Trusted freshness/replay protection: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Full SmolVLA integration: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Learned training: NOT PERFORMED")

section("DAY 32 RESEARCH CLOSURE COMPLETE")
