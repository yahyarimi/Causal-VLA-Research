"""Day 31 Block 4: final instruction-provenance research closure.

Consolidates recorded evidence, prepares research reports,
verifies scientific restrictions, and commits Day 31.

No model loading, adapter injection, optimizer, or training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "24ded61"

SCRIPT = "experiments/day31/04_close_day31.py"
EVIDENCE = "outputs/day31/04_final_gate_review.json"
NOTE = "notes/day31_block4_final_research_closure.md"

SOURCES = {
    "day30": "outputs/day30/04_final_gate_review.json",
    "block1": "outputs/day31/01_instruction_acquisition_audit.json",
    "block2": "outputs/day31/02_runtime_instruction_provenance.json",
    "block3": "outputs/day31/03_cuda_instruction_provenance.json",
}

CONTRACT = "src/reasoning/runtime_instruction_provenance.py"
ADAPTER_BOUNDARY = "src/reasoning/adapter_authorization.py"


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


def run_git(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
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


def file_hash(relative):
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

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Exclusive creation prevents overwriting prior reports.
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content.rstrip("\n") + "\n")


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 31 BLOCK 4 — FINAL RESEARCH CLOSURE")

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
    git("config", "user.email") ==
    "yahyarimi01@gmail.com",
    "Unexpected Git author identity",
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Block 3 baseline verified")
print("PASS: repository synchronized")
print("PASS: expected Git identity")
print("PASS: only Block 4 script is untracked")


section("1. LOAD PREVIOUS RESEARCH EVIDENCE")

day30 = read_json(SOURCES["day30"])
b1 = read_json(SOURCES["block1"])
b2 = read_json(SOURCES["block2"])
b3 = read_json(SOURCES["block3"])

require(
    day30["status"] == "DAY30_EVIDENCE_REVIEW_PASSED",
    "Day 30 not fully closed",
)

blocks = (
    (
        1,
        b1,
        "bb1de85",
        "INSTRUCTION_ACQUISITION_AUDIT_PASSED",
    ),
    (
        2,
        b2,
        "ab9b966",
        "LOCAL_RUNTIME_PROVENANCE_CONTRACT_TESTS_PASSED",
    ),
    (
        3,
        b3,
        "e788693",
        "CUDA_INSTRUCTION_PROVENANCE_TESTS_PASSED",
    ),
)

for number, record, baseline, expected_status in blocks:
    require(
        record["research_day"] == 31,
        f"Incorrect research day in Block {number}",
    )

    require(
        record["block"] == number,
        f"Incorrect block identity: {number}",
    )

    require(
        record["baseline_commit"] == baseline,
        f"Incorrect baseline for Block {number}",
    )

    require(
        record["status"] == expected_status,
        f"Block {number} did not pass",
    )

    timestamp = datetime.fromisoformat(
        record["execution_recorded_at"]
    )

    require(
        timestamp.tzinfo is not None,
        f"Block {number} timestamp lacks timezone",
    )

    print(f"PASS: Block {number} evidence verified")

print("PASS: Day 30 final evidence verified")


section("2. VERIFY BLOCK 1 SOURCE AUDIT")

require(
    b1["tracked_python_files_inspected"] >= 220,
    "Insufficient source inspection evidence",
)

require(
    b1["source_parse_failures"] == [],
    "Source parsing failures recorded",
)

require(
    b1["local_instruction_consistency"] is True,
    "Local instruction consistency not verified",
)

require(
    b1["local_observation_consistency"] is True,
    "Local observation consistency not verified",
)

require(
    b1["split"] == "train",
    "Unexpected research dataset split",
)

require(
    b1["runtime_dataflow_inventory_proven_complete"]
    is False,
    "Unsupported complete-dataflow claim",
)

require(
    len(b1["trust_levels"]) == 6,
    "Instruction trust-level inventory incomplete",
)

require(
    all(
        level["runtime_authenticated"] is False
        for level in b1["trust_levels"]
    ),
    "Trust classification incorrectly authenticates runtime",
)

print(
    "PASS: Python files inspected:",
    b1["tracked_python_files_inspected"],
)

print("PASS: zero source parsing failures")
print("PASS: six instruction trust classifications")
print("PASS: local instruction and observation consistency")
print("PASS: runtime data-flow completeness not claimed")


section("3. VERIFY BLOCK 2 PROVENANCE CONTRACT")

require(
    b2["source_kind"] == "local_libero_hdf5_diagnostic",
    "Unexpected Block 2 instruction source",
)

require(
    b2["diagnostic_only_contract"] is True,
    "Provenance contract not diagnostic-only",
)

for field in (
    "local_instruction_consistency_verified",
    "local_observation_consistency_verified",
    "episode_timestep_claim_consistency_verified",
    "local_binding_consistency_verified",
    "untrusted_source_promotion_rejected",
    "offline_reasoning_labels_rejected",
    "tested_parameter_integrity_preserved",
    "tested_projection_output_unchanged",
):
    require(
        b2[field] is True,
        "Block 2 evidence incomplete: " + field,
    )

require(
    b2["negative_tests_passed"] == 37,
    "Expected 37 Block 2 negative tests",
)

require(
    len(b2["negative_test_names"]) == 37,
    "Block 2 negative-test inventory incomplete",
)

require(
    len(set(b2["negative_test_names"])) == 37,
    "Duplicate Block 2 test names",
)

require(
    b2["adapter_guard_regression_tests"] == 3,
    "Expected three adapter regression tests",
)

require(
    b2["tested_forward_hook_registration_attempts"] == 0,
    "Block 2 unauthorized hook attempt",
)

print("PASS: diagnostic provenance contract verified")
print("PASS: 34 provenance tests recorded")
print("PASS: 3 adapter regression tests recorded")
print("PASS: 37 Block 2 negative tests")
print("PASS: no tested forward-hook registration")


section("4. VERIFY BLOCK 3 CUDA RESEARCH")

require(
    b3["compute_device"] == "cuda",
    "CUDA execution unverified",
)

gpu = b3["gpu_details"]

require(
    "RTX 3050" in gpu["name"],
    "Unexpected CUDA GPU",
)

require(
    b3["source_kind"] ==
    "descriptor_bound_local_libero_hdf5",
    "Unexpected CUDA dataset source",
)

for field in (
    "real_libero_train_observations_used",
    "fresh_hdf5_tensor_continuity_verified",
    "local_instruction_consistency_verified",
    "local_observation_consistency_verified",
    "diagnostic_only_instruction_contract",
):
    require(
        b3[field] is True,
        "Block 3 observation evidence incomplete: " + field,
    )

require(
    b3["provenance_negative_tests_passed"] == 27,
    "Expected 27 CUDA provenance tests",
)

require(
    b3["adapter_negative_tests_passed"] == 17,
    "Expected 17 CUDA adapter tests",
)

require(
    b3["total_negative_tests_passed"] == 44,
    "Expected 44 Block 3 tests",
)

require(
    b3["independent_fallback_tests_included"] == 3,
    "Expected three fallback tests",
)

require(
    len(b3["provenance_negative_test_names"]) == 27
    and len(set(b3["provenance_negative_test_names"])) == 27,
    "Incomplete CUDA provenance test inventory",
)

require(
    len(b3["adapter_negative_test_names"]) == 17
    and len(set(b3["adapter_negative_test_names"])) == 17,
    "Incomplete CUDA adapter test inventory",
)

require(
    set(b3["reviewed_adapter_interfaces"]) == {
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    },
    "Reviewed adapter interface inventory incomplete",
)

print("PASS: CUDA GPU:", gpu["name"])
print("PASS: real LIBERO observation continuity")
print("PASS: 27 provenance negative tests")
print("PASS: 17 adapter negative tests")
print("PASS: three fallback tests included")
print("PASS: 44 total Block 3 negative tests")


section("5. VERIFY SOURCE AND TENSOR CONTINUITY")

for field in (
    "source_episode",
    "source_timestep",
    "instruction_sha256",
    "observation_sha256",
    "local_binding_sha256",
):
    require(
        b1[field] == b2[field] == b3[field],
        "Cross-block mismatch: " + field,
    )

require(
    b3["source_episode"] == "demo_0",
    "Unexpected episode",
)

require(
    b3["source_timestep"] == 19,
    "Unexpected timestep",
)

day30_cuda = read_json(
    "outputs/day30/03_cuda_adapter_authorization.json"
)

require(
    b3["policy_tensor_sha256"] ==
    day30_cuda["policy_tensor_sha256"],
    "Policy tensor fingerprint changed",
)

print("PASS: real LIBERO TRAIN episode demo_0")
print("PASS: timestep 19")
print("PASS: instruction SHA-256 continuity")
print("PASS: observation SHA-256 continuity")
print("PASS: local binding SHA-256 continuity")
print("PASS: policy tensor SHA-256 continuity")

print(
    "NOTE: matching hashes are local consistency "
    "evidence, not independent authentication"
)


section("6. VERIFY CUDA PARAMETER AND HOOK INTEGRITY")

require(
    b3["forward_hook_registration_attempts"] == 0,
    "Unauthorized CUDA hook attempt detected",
)

require(
    b3["unexpected_forward_hooks"] == 0,
    "Unexpected CUDA forward hooks",
)

for field in (
    "projection_output_unchanged",
    "projection_parameters_unchanged",
    "adapter_parameters_unchanged",
    "parameter_gradients_absent",
):
    require(
        b3[field] is True,
        "CUDA integrity evidence incomplete: " + field,
    )

print("PASS: zero tested CUDA hook-registration attempts")
print("PASS: CUDA projection output unchanged")
print("PASS: projection parameters unchanged")
print("PASS: adapter parameters unchanged")
print("PASS: no unexpected parameter gradients")


section("7. VERIFY CURRENT IMPLEMENTATION")

for relative in (CONTRACT, ADAPTER_BOUNDARY):
    path = ROOT / relative

    require(
        path.is_file() and not path.is_symlink(),
        "Required source missing: " + relative,
    )

    source = path.read_text(encoding="utf-8")
    ast.parse(source)

    print("PASS:", relative)

contract_source = (
    ROOT / CONTRACT
).read_text(encoding="utf-8")

authorization_source = (
    ROOT / ADAPTER_BOUNDARY
).read_text(encoding="utf-8")

for interface in (
    "LocalInstructionProvenanceClaim",
    "InstructionProvenanceDecision",
    "build_local_diagnostic_claim",
    "audit_local_instruction_claim",
    "require_authenticated_runtime_instruction",
):
    require(
        interface in contract_source,
        "Missing provenance interface: " + interface,
    )

require(
    "Runtime instruction denied:" in contract_source,
    "Runtime instruction boundary not fail-closed",
)

require(
    "class AdapterAuthorizationBoundary" in
    authorization_source,
    "Central adapter authorization missing",
)

require(
    "Adapter injection denied:" in authorization_source,
    "Adapter authorization denial not found",
)

print("PASS: diagnostic provenance contract retained")
print("PASS: runtime instruction denial retained")
print("PASS: central adapter authorization retained")


section("8. VERIFY SCIENTIFIC RESTRICTIONS")

for number, record in (
    (1, b1),
    (2, b2),
    (3, b3),
):
    for gate in ("G5", "G6", "G7"):
        require(
            record["gates"][gate] == "UNVERIFIED",
            f"Block {number}: {gate} prematurely promoted",
        )

    require(
        record["training_readiness"] is False,
        f"Block {number}: training readiness changed",
    )

    require(
        record["training_performed"] is False,
        f"Block {number}: training incorrectly claimed",
    )

    require(
        record["optimizer_steps"] == 0,
        f"Block {number}: unexpected optimizer steps",
    )

for field in (
    "independent_dataset_authenticated",
    "external_instruction_origin_authenticated",
    "runtime_instruction_authenticated",
    "non_oracle_reasoning_generator_verified",
    "global_adapter_enforcement_verified",
    "dynamic_code_replacement_resistance_verified",
    "full_smolvla_integration_verified",
    "adapter_conditioning_authorized",
    "full_smolvla_loaded",
    "optimizer_created",
):
    require(
        b3[field] is False,
        "Unsupported scientific claim: " + field,
    )

for gate in ("G5", "G6", "G7"):
    require(
        day30["gates"][gate] == "UNVERIFIED",
        "Day 30 gate inconsistent: " + gate,
    )

print("PASS: independent dataset origin UNVERIFIED")
print("PASS: runtime instruction authenticity UNVERIFIED")
print("PASS: non-oracle reasoning source UNVERIFIED")
print("PASS: global adapter enforcement UNVERIFIED")
print("PASS: full SmolVLA integration UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("9. PREPARE COLLISION-SAFE REPORT PATHS")

# Use the actual Block 3 execution date,
# not the Day 31 research sequence number.
block3_time = datetime.fromisoformat(
    b3["execution_recorded_at"]
)

report_date = block3_time.date().isoformat()

closure_time = (
    datetime.now().astimezone().isoformat()
)

DAILY = f"reports/daily/{report_date}_day31.md"
PROGRESS = (
    f"reports/daily/{report_date}_day31_progress.md"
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
print("PASS: existing reports will be preserved")


section("10. PREPARE FINAL RESEARCH GATE EVIDENCE")

remaining_requirements = [
    "Independently verify original dataset acquisition",
    "Establish a trusted runtime instruction acquisition channel",
    "Authenticate instruction origin outside caller-controlled metadata",
    "Bind authenticated instructions to live episode and timestep",
    "Verify a non-oracle inference-time reasoning generator",
    "Review remaining unguarded or dynamic adapter integration paths",
    "Verify full SmolVLA inference integration",
    "Evaluate actual task performance and reasoning-action faithfulness",
    "Complete independent G5/G6/G7 gate requirements",
]

final = {
    "research_day": 31,
    "reporting_date": report_date,
    "closure_execution_recorded_at": closure_time,
    "starting_commit": BASELINE,
    "status": "DAY31_EVIDENCE_REVIEW_PASSED",
    "completed_blocks": [1, 2, 3, 4],
    "block_commits": {
        "block1": "ab9b966",
        "block2": "e788693",
        "block3": "24ded61",
    },
    "research_focus":
        "diagnostic_runtime_instruction_provenance",
    "tracked_python_files_inspected":
        b1["tracked_python_files_inspected"],
    "source_parse_failures": 0,
    "trust_classes_reviewed": 6,
    "diagnostic_provenance_contract_implemented": True,
    "reviewed_adapter_interfaces": [
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    ],
    "block2_provenance_tests_passed": 34,
    "block2_adapter_regression_tests_passed": 3,
    "block2_total_negative_tests_passed": 37,
    "block3_provenance_tests_passed": 27,
    "block3_cuda_adapter_tests_passed": 17,
    "block3_total_negative_tests_passed": 44,
    "total_negative_tests_passed": 81,
    "fallback_tests_included_in_block3": 3,
    "cuda_device": gpu["name"],
    "real_libero_train_observations_used": True,
    "local_instruction_consistency_verified": True,
    "local_observation_consistency_verified": True,
    "fresh_hdf5_tensor_continuity_verified": True,
    "local_episode_timestep_claim_consistency_verified": True,
    "tested_cuda_forward_hook_registration_attempts": 0,
    "tested_projection_output_unchanged": True,
    "tested_projection_parameters_unchanged": True,
    "tested_adapter_parameters_unchanged": True,
    "tested_parameter_gradients_absent": True,
    "original_dataset_authenticated": False,
    "external_instruction_origin_authenticated": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_enforcement_verified": False,
    "dynamic_code_replacement_resistance_verified": False,
    "full_smolvla_integration_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded_in_day31": False,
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
        name: file_hash(path)
        for name, path in SOURCES.items()
    },
    "implementation_sha256": {
        CONTRACT: file_hash(CONTRACT),
        ADAPTER_BOUNDARY: file_hash(ADAPTER_BOUNDARY),
    },
}

write_new(
    EVIDENCE,
    json.dumps(final, indent=2),
)

print("PASS: final Day 31 gate review saved")


section("11. CREATE DETAILED DAILY RESEARCH REPORT")

daily = f"""# Day 31 — MSc Thesis Research Report

**Reporting date:** {report_date}

**Final closure executed:** {closure_time}

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Daily Research Objective

Investigate task-instruction acquisition and provenance
in the LIBERO-based VLA research pipeline.

Develop a diagnostic provenance contract that verifies
local instruction–observation consistency without
mistaking local metadata agreement for independently
authenticated robot runtime instructions.

## Starting Research State

Day 30 closed with three reviewed adapter-injection
interfaces operating under a deny-by-default authorization
policy.

However, genuine runtime instruction origin was
not independently authenticated.

G5/G6/G7 remained unverified, and training was not
authorized.

## Block 1 — Instruction Acquisition Audit

**Git commit:** `ab9b966`

Inspected **{b1['tracked_python_files_inspected']}**
tracked Python files, with zero parsing failures.

Reviewed:

- LIBERO HDF5 `problem_info` instruction metadata.
- Descriptor-bound observation reading.
- Local instruction and observation binding.
- Offline instruction agreement.
- Inference source and temporal provenance boundaries.
- Centralized adapter authorization.

Reopened the real LIBERO-Spatial TRAIN sample:

- Episode: `{b1['source_episode']}`
- Timestep: `{b1['source_timestep']}`

Confirmed local consistency with the earlier research
record and classified six instruction trust levels.

**Finding:** An instruction matching local HDF5
metadata does not authenticate its independent origin
or its assignment to a live robot episode.

## Block 2 — Diagnostic Instruction Provenance Contract

**Git commit:** `e788693`

Created:

`src/reasoning/runtime_instruction_provenance.py`

Implemented:

- Local instruction provenance claims.
- Source classification.
- Episode and timestep consistency checks.
- Instruction and observation fingerprint comparisons.
- Local binding verification.
- Rejection of caller-asserted authentication.
- Rejection of unverified external attestations.
- Rejection of offline gold reasoning labels.
- Fail-closed runtime instruction requirement.

### CPU Verification

- **34 provenance negative tests passed.**
- **3 adapter-authorization regression tests passed.**
- **37 total negative tests passed.**

Tested model parameters and projection output remained
unchanged.

No unauthorized hook-registration attempts were
observed on the tested projection.

## Block 3 — CUDA Provenance and Adapter Isolation

**Git commit:** `24ded61`

GPU: **{gpu['name']}**

Reopened the same real LIBERO TRAIN observation and
verified its locally bound instruction.

Confirmed fresh HDF5-to-tensor continuity and
agreement with previously recorded fingerprints.

Transferred model-shaped observation tensors to CUDA.

### CUDA Verification

- **27 instruction-provenance negative tests passed.**
- **17 adapter-isolation negative tests passed.**
- **44 total negative tests passed.**

Three independent denial-fallback tests were included
within the 17 adapter tests.

The tests rejected:

- Substituted task instructions.
- Unsupported instruction-origin claims.
- Forged external attestations.
- Caller-declared runtime authentication.
- Incorrect episode and timestep claims.
- Altered observation and instruction fingerprints.
- Offline gold reasoning inputs.
- Unauthorized historical and guarded adapter requests.

The tested CUDA projection and adapter parameters
remained unchanged.

No unexpected gradients, hooks or forward-hook
registration attempts were observed.

## Block 4 — Final Research Evidence Review

Verified evidence from all three earlier blocks,
confirmed cross-block fingerprint continuity,
and consolidated the gate decisions.

Prepared the daily report, advisor progress summary
and final structured gate review.

## Day 31 Results Summary

| Research verification | Result |
|---|---|
| Source files inspected | {b1['tracked_python_files_inspected']} |
| Instruction trust classes reviewed | 6 |
| Block 2 provenance tests | 34 passed |
| Block 2 adapter regression tests | 3 passed |
| Block 3 provenance tests | 27 passed |
| Block 3 CUDA adapter tests | 17 passed |
| Total Day 31 negative tests | 81 passed |
| Tested CUDA forward-hook registration attempts | 0 |
| Tested CUDA parameter integrity | Preserved |
| Original dataset authenticity | UNVERIFIED |
| Runtime instruction authenticity | UNVERIFIED |
| Non-oracle reasoning generator | UNVERIFIED |
| Global adapter enforcement | UNVERIFIED |
| Full SmolVLA inference integration | UNVERIFIED |
| Optimizer steps | 0 |

## Scientific Interpretation

The main contribution of Day 31 is a provenance
contract that distinguishes diagnostic consistency
from trusted instruction acquisition.

It validates selected local source claims against
the recorded observation–instruction relationship.

However, local SHA-256 fingerprints, HDF5 metadata,
and self-attested temporal information do not
independently authenticate a robot's active task.

The CUDA tests provide evidence that the reviewed
adapter interfaces continue to deny unauthorized
reasoning-conditioning requests.

The experiments do not establish protection against
arbitrary PyTorch hooks, unreviewed integration
pathways, or runtime code replacement.

They do not demonstrate improved robotic task
performance or causal reasoning–action faithfulness.

No full SmolVLA model was loaded for Day 31.
No learned training or optimizer steps occurred.

## Remaining Research Priorities

1. Independent dataset acquisition evidence.
2. Authenticated runtime instruction source.
3. Trusted episode and timestep association.
4. Non-oracle inference-time reasoning generator.
5. Broader adapter-integration review.
6. Full SmolVLA inference-boundary evaluation.
7. Policy and reasoning-action faithfulness metrics.
8. Independent completion of G5/G6/G7.

## Research Gate Decision

- Diagnostic provenance consistency:
  **VERIFIED IN TESTED SCOPE**
- Independent instruction origin: **UNVERIFIED**
- Runtime instruction authentication: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Full SmolVLA integration: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5: **UNVERIFIED**
- G6: **UNVERIFIED**
- G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Git History

- Block 1: `ab9b966`
- Block 2: `e788693`
- Block 3: `24ded61`
- Block 4: Final closure commit containing this report.
"""

write_new(DAILY, daily)

print("PASS: detailed daily research report saved")


section("12. CREATE ADVISOR PROGRESS SUMMARY")

progress = f"""# MSc Thesis Progress Summary — Day 31

**Reporting date:** {report_date}

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Research Objective

Strengthen task-instruction provenance checks in the
LIBERO-based VLA research pipeline.

## Work Completed

Audited {b1['tracked_python_files_inspected']} Python
files and reviewed the current instruction acquisition,
observation binding and authorization interfaces.

Implemented a diagnostic instruction-provenance contract
that associates a local task instruction with an
observation record, episode identity, timestep and
source fingerprints.

The contract rejects unsupported source claims,
forged attestations, substituted instructions and
offline gold reasoning labels.

## Experimental Results

- 34 CPU provenance negative tests passed.
- 3 CPU adapter regression tests passed.
- 27 CUDA provenance negative tests passed.
- 17 CUDA adapter-isolation tests passed.
- 81 total Day 31 negative tests passed.
- Real LIBERO observation-to-tensor continuity retained.
- Zero tested CUDA forward-hook registration attempts.
- Tested projection and adapter parameters unchanged.

## Research Significance

The implementation separates local task-instruction
consistency from genuine runtime authentication.

It helps prevent unsupported instruction-origin claims
from being treated as authorization evidence in the
reviewed inference interfaces.

## Current Limitations

The original dataset and runtime instruction origins
have not been independently authenticated.

A validated non-oracle reasoning generator and full
SmolVLA inference integration remain outstanding.

Global adapter enforcement is not established.

No learned training or task-success improvement
was demonstrated.

## Next Research Priority

Identify what external instruction-acquisition evidence
is actually available, establish an appropriately
trusted runtime boundary if feasible, and evaluate
the remaining inference dependencies.

## Research Gates

- Runtime instruction authenticity: **UNVERIFIED**
- G5/G6/G7: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
"""

write_new(PROGRESS, progress)

print("PASS: advisor progress summary saved")


section("13. CREATE BLOCK 4 RESEARCH NOTE")

note = f"""# Day 31 Block 4 — Final Research Closure

**Reporting date:** {report_date}

**Closure executed:** {closure_time}

**Starting commit:** `{BASELINE}`

## Final Evidence Review

The following research evidence was verified:

- Block 1 source and instruction acquisition audit.
- Block 2 diagnostic provenance contract.
- Block 3 CUDA provenance and adapter-isolation tests.
- Prior Day 30 centralized adapter authorization evidence.

## Verified Results

- {b1['tracked_python_files_inspected']} tracked source
  files inspected.
- Six diagnostic instruction trust classifications.
- 34 Block 2 provenance negative tests passed.
- Three Block 2 adapter regression tests passed.
- 27 CUDA provenance negative tests passed.
- 17 CUDA adapter tests passed.
- **81 total Day 31 negative tests passed.**
- Local LIBERO instruction and observation continuity.
- Zero tested CUDA hook-registration attempts.
- Tested projection and adapter parameter integrity.

## Scientific Restrictions

Local instruction and observation consistency do not
authenticate independent runtime instruction origin.

Caller-supplied trust assertions cannot authorize
reasoning conditioning.

Global adapter enforcement and unreviewed hook
pathways remain outside the established guarantee.

No full SmolVLA inference or learned training
occurred during Day 31.

## Final Gate Decision

- Local diagnostic provenance: **TESTED**
- Independent dataset origin: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Full SmolVLA integration: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Final Research Artifacts

- `{EVIDENCE}`
- `{DAILY}`
- `{PROGRESS}`

## Next Research Activity

Review external instruction-acquisition dependencies
and define what independently trusted evidence
would be necessary before runtime authentication
could be considered.
"""

write_new(NOTE, note)

print("PASS: final research closure note saved")


section("14. VERIFY EXACTLY FIVE ARTIFACTS")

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
        "Missing research artifact: " + relative,
    )

    if path.suffix == ".md":
        content = path.read_text(
            encoding="utf-8"
        )

        require(
            "UNVERIFIED" in content,
            "Missing research caveat: " + relative,
        )

        require(
            "ZERO" in content,
            "Missing optimizer restriction: " + relative,
        )

    print("PASS:", relative)

print("PASS: exactly five Block 4 artifacts verified")
print("PASS: prior daily research reports preserved")


section("15. STAGE AND VALIDATE")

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


section("16. COMMIT DAY 31 FINAL CLOSURE")

run_git(
    "commit",
    "-m",
    "Day 31 Block 4: finalize instruction provenance research",
)

commit = git(
    "rev-parse",
    "--short",
    "HEAD",
)

print("PASS: Day 31 final closure committed")
print("Commit:", commit)


section("17. PUSH TO PRIVATE GITHUB")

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


section("DAY 31 — FINAL RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: CLOSED")
print("Final Git commit:", commit)
print("Daily research report: SAVED")
print("Advisor progress summary: SAVED")
print("Final gate review: SAVED")
print("Tracked Python source files inspected:",
      b1["tracked_python_files_inspected"])
print("CPU negative tests: 37 PASSED")
print("CUDA negative tests: 44 PASSED")
print("Total Day 31 negative tests: 81 PASSED")
print("Tested CUDA hook-registration attempts: ZERO")
print("Independent dataset origin: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Full SmolVLA integration: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Learned training: NOT PERFORMED")

section("DAY 31 RESEARCH CLOSURE COMPLETE")
