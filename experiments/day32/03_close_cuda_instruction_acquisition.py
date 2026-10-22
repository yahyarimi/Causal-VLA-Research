"""Day 32 Block 3: CUDA acquisition evidence and Git closure.

Validate the recorded experiment, create the research note,
and commit only the approved Block 3 artifacts.

No GPU experiment rerun, optimizer, training, or adapter injection.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "2f05f30"

EXPERIMENT = (
    "experiments/day32/"
    "03_verify_cuda_instruction_acquisition.py"
)
CLOSURE = (
    "experiments/day32/"
    "03_close_cuda_instruction_acquisition.py"
)
EVIDENCE = (
    "outputs/day32/"
    "03_cuda_instruction_acquisition.json"
)
NOTE = (
    "notes/day32_block3_cuda_instruction_acquisition.md"
)

ARTIFACTS = {EXPERIMENT, CLOSURE, EVIDENCE, NOTE}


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
    # Preserve the leading spaces in porcelain status records.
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
        "Missing research evidence: " + relative,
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


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 32 BLOCK 3 — CUDA RESEARCH EVIDENCE CLOSURE")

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
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

require(
    git("config", "user.email")
    == "yahyarimi01@gmail.com",
    "Unexpected Git author identity",
)

print("PASS: Block 2 closing commit verified")
print("PASS: repository synchronized")
print("PASS: Git author verified")


section("1. VERIFY INITIAL ARTIFACT SCOPE")

expected_initial = {
    "?? " + EXPERIMENT,
    "?? " + CLOSURE,
    "?? " + EVIDENCE,
}

require(
    status() == expected_initial,
    "Unexpected repository changes: "
    + repr(sorted(status())),
)

require(
    not (ROOT / NOTE).exists(),
    "Refusing to overwrite existing Block 3 note",
)

for relative in (EXPERIMENT, CLOSURE, EVIDENCE):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Missing or invalid artifact: " + relative,
    )

    if path.suffix == ".py":
        ast.parse(path.read_text(encoding="utf-8"))

    print("PASS:", relative)

print("PASS: exactly three initial artifacts")
print("PASS: no unrelated repository modifications")


section("2. VERIFY PREVIOUS BLOCK EVIDENCE")

b1 = load_json(
    "outputs/day32/01_instruction_acquisition_audit.json"
)

b2 = load_json(
    "outputs/day32/02_instruction_acquisition_contract.json"
)

day31 = load_json(
    "outputs/day31/04_final_gate_review.json"
)

day31_cuda = load_json(
    "outputs/day31/03_cuda_instruction_provenance.json"
)

require(
    b1["status"]
    == "INSTRUCTION_ACQUISITION_EVIDENCE_AUDIT_PASSED",
    "Block 1 audit incomplete",
)

require(
    b2["status"]
    == "FAIL_CLOSED_ACQUISITION_CONTRACT_TESTS_PASSED",
    "Block 2 contract incomplete",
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
    b1["tracked_python_files_inspected"] == 231,
    "Block 1 source inventory mismatch",
)

require(
    b1["source_parse_failures"] == [],
    "Source parsing failures recorded",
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
    day31["status"] == "DAY31_EVIDENCE_REVIEW_PASSED",
    "Day 31 research incomplete",
)

require(
    day31["total_negative_tests_passed"] == 81,
    "Day 31 closing evidence mismatch",
)

require(
    day31_cuda["status"]
    == "CUDA_INSTRUCTION_PROVENANCE_TESTS_PASSED",
    "Previous CUDA reference incomplete",
)

print("PASS: Block 1 acquisition audit")
print("PASS: Block 2 fail-closed acquisition contract")
print("PASS: previous 55 Day 32 negative tests")
print("PASS: Day 31 CUDA reference")


section("3. VERIFY BLOCK 3 CUDA EXPERIMENT")

report = load_json(EVIDENCE)

require(
    report["research_day"] == 32
    and report["block"] == 3,
    "Incorrect research day or block",
)

require(
    report["baseline_commit"] == BASELINE,
    "Incorrect experiment baseline",
)

require(
    report["status"]
    == "CUDA_ACQUISITION_BOUNDARY_TESTS_PASSED",
    "Block 3 experiment did not pass",
)

timestamp = datetime.fromisoformat(
    report["execution_recorded_at"]
)

require(
    timestamp.tzinfo is not None,
    "Experiment timestamp lacks timezone",
)

require(
    report["compute_device"] == "cuda",
    "CUDA execution not recorded",
)

gpu = report["gpu_details"]

require(
    "RTX 3050" in gpu["name"],
    "Unexpected CUDA GPU",
)

require(
    gpu["total_mib"] > 0
    and gpu["free_mib_at_start"] >= 256,
    "CUDA memory information inconsistent",
)

print("PASS: CUDA experiment identity verified")
print("PASS: execution timestamp preserved")
print("GPU:", gpu["name"])
print("PASS: CUDA execution evidence verified")


section("4. VERIFY REAL LIBERO SOURCE CONTINUITY")

require(
    report["source_kind"]
    == "descriptor_bound_local_libero_hdf5",
    "Unexpected dataset source",
)

require(
    report["source_episode"] == "demo_0",
    "Unexpected LIBERO episode",
)

require(
    report["source_timestep"] == 19,
    "Unexpected LIBERO timestep",
)

require(
    report["source_episode"] == b2["source_episode"],
    "Episode differs from Block 2",
)

require(
    report["source_timestep"] == b2["source_timestep"],
    "Timestep differs from Block 2",
)

for field in (
    "instruction_sha256",
    "observation_sha256",
    "local_binding_sha256",
):
    require(
        report[field] == b2[field] == day31_cuda[field],
        "Source fingerprint mismatch: " + field,
    )

require(
    report["policy_tensor_sha256"]
    == day31_cuda["policy_tensor_sha256"],
    "Policy tensor fingerprint mismatch",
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
        report[field] is True,
        "Incomplete observation evidence: " + field,
    )

print("PASS: real LIBERO TRAIN episode demo_0")
print("PASS: timestep 19")
print("PASS: instruction fingerprint continuity")
print("PASS: observation fingerprint continuity")
print("PASS: local binding fingerprint continuity")
print("PASS: policy tensor fingerprint continuity")
print("PASS: real observation tensors transferred to CUDA")
print("PASS: CPU-to-CUDA tensor values preserved")


section("5. VERIFY ACQUISITION NEGATIVE TEST INVENTORY")

acquisition_names = report[
    "acquisition_negative_test_names"
]

require(
    report["acquisition_negative_tests_passed"] == 55,
    "Expected 55 acquisition negative tests",
)

require(
    isinstance(acquisition_names, list)
    and len(acquisition_names) == 55
    and len(set(acquisition_names)) == 55,
    "Acquisition negative-test inventory incomplete",
)

critical_acquisition_tests = {
    "untrusted issuer identity rejected",
    "cross-issuer identity rejected",
    "untrusted session rejected",
    "cross-session substitution rejected",
    "caller-selected public key rejected",
    "untrusted signature rejected",
    "self-attested nonce rejected",
    "repeated nonce assertion rejected",
    "claimed old issuance time rejected",
    "claimed expired time rejected",
    "asserted_runtime_authenticated=True rejected",
    "asserted_fresh=True rejected",
    "asserted_replay_free=True rejected",
    "gold reasoning vector rejected",
    "instruction replacement rejected",
    "instruction whitespace substitution rejected",
    "cross-episode identity rejected",
    "earlier timestep rejected",
    "later timestep rejected",
    "modified instruction fingerprint rejected",
    "modified observation fingerprint rejected",
    "modified binding fingerprint rejected",
    "invalid source record rejected",
    "locally valid claim cannot authenticate runtime",
}

require(
    critical_acquisition_tests.issubset(
        set(acquisition_names)
    ),
    "Critical acquisition tests missing",
)

print("PASS: 55 unique acquisition negative tests")
print("PASS: issuer and cross-session substitution tests")
print("PASS: self-attested nonce and time claim rejection")
print("PASS: instruction and observation substitution tests")
print("PASS: valid local claim cannot authenticate runtime")


section("6. VERIFY CUDA ADAPTER NEGATIVE TESTS")

adapter_names = report[
    "cuda_adapter_negative_test_names"
]

required_adapter_tests = {
    "central authorization denied",
    "historical direct adapter denied",
    "zero reasoning IDs denied",
    "nonzero reasoning IDs denied",
    "inference guard without IDs denied",
    "inference guard with IDs denied",
    "temporal guard without IDs denied",
    "temporal guard with IDs denied",
    "substituted instruction inference denied",
    "self-attested instruction substitution denied",
    "modified observation inference denied",
    "self-attested observation substitution denied",
    "gold reasoning inference payload denied",
    "gold reasoning temporal payload denied",
    "self-attested session inference denied",
    "self-attested session temporal denied",
    "historical direct fallback denied",
    "inference guard fallback denied",
    "temporal guard fallback denied",
}

require(
    report["cuda_adapter_negative_tests_passed"] == 19,
    "Expected 19 CUDA adapter negative tests",
)

require(
    isinstance(adapter_names, list)
    and len(adapter_names) == 19
    and len(set(adapter_names)) == 19
    and set(adapter_names) == required_adapter_tests,
    "CUDA adapter negative-test inventory incomplete",
)

require(
    report["independent_fallback_tests_included"] == 3,
    "Expected three fallback tests",
)

require(
    set(report["reviewed_adapter_interfaces"]) == {
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    },
    "Adapter interface inventory incomplete",
)

require(
    report["total_negative_tests_passed"] == 74,
    "Expected 74 total Block 3 negative tests",
)

print("PASS: 19 CUDA adapter negative tests")
print("PASS: three fallback tests included in the 19")
print("PASS: 74 Block 3 negative tests")


section("7. VERIFY CUDA PARAMETER AND HOOK INTEGRITY")

require(
    report["tested_forward_hook_registration_attempts"] == 0,
    "Unauthorized hook-registration attempts recorded",
)

require(
    report["unexpected_forward_hooks"] == 0,
    "Unexpected forward hooks recorded",
)

for field in (
    "tested_projection_output_unchanged",
    "tested_projection_parameters_unchanged",
    "tested_adapter_parameters_unchanged",
    "parameter_gradients_absent",
):
    require(
        report[field] is True,
        "Incomplete CUDA integrity evidence: " + field,
    )

print("PASS: zero tested hook-registration attempts")
print("PASS: CUDA projection output unchanged")
print("PASS: projection parameters unchanged")
print("PASS: adapter parameters unchanged")
print("PASS: no unexpected parameter gradients")


section("8. VERIFY SCIENTIFIC LIMITATIONS")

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
        report[field] is False,
        "Unsupported scientific claim: " + field,
    )

require(
    report["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        report["gates"][gate] == "UNVERIFIED",
        "Research gate prematurely promoted: " + gate,
    )

print("PASS: no cryptographic authentication claimed")
print("PASS: no persistent anti-replay cache claimed")
print("PASS: external issuer authentication UNVERIFIED")
print("PASS: trusted replay protection UNVERIFIED")
print("PASS: runtime instruction authenticity UNVERIFIED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: global adapter enforcement UNVERIFIED")
print("PASS: full SmolVLA integration UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("9. CREATE BLOCK 3 RESEARCH NOTE")

note = f"""# Day 32 Block 3 — CUDA Instruction Acquisition Boundary Verification

**Experiment executed:** {report['execution_recorded_at']}

**Starting Git commit:** `{BASELINE}`

## Research Objective

Evaluate the fail-closed instruction acquisition
contract alongside real LIBERO-Spatial observation
tensors on CUDA.

The experiment tests unsupported acquisition claims,
cross-session substitutions, temporal assertions,
instruction manipulation and adapter isolation.

## Experimental Environment

- GPU: **{gpu['name']}**
- Total GPU memory: **{gpu['total_mib']} MiB**
- Free GPU memory at start: **{gpu['free_mib_at_start']} MiB**
- Dataset: **LIBERO-Spatial**
- Split: **TRAIN**
- Episode: **{report['source_episode']}**
- Timestep: **{report['source_timestep']}**

The experiment reopened the local descriptor-bound
HDF5 observation source and converted its policy
observation tensors to CUDA.

## Source Continuity

- Instruction SHA-256:
  `{report['instruction_sha256']}`
- Observation SHA-256:
  `{report['observation_sha256']}`
- Local binding SHA-256:
  `{report['local_binding_sha256']}`
- Policy tensor SHA-256:
  `{report['policy_tensor_sha256']}`

All fingerprints agreed with the previously
recorded local research evidence.

CPU-to-CUDA tensor values were preserved.

These checks establish local continuity only,
not independent dataset or instruction authenticity.

## Acquisition Contract Verification

**55 acquisition negative tests passed.**

The tested acquisition boundary rejected:

- Untrusted and cross-issuer identity claims.
- Untrusted and cross-session identity claims.
- Caller-selected public keys and signatures.
- Unsupported nonce assertions.
- Unsupported issue and expiry timestamps.
- Self-declared runtime authenticity.
- Self-declared freshness and replay protection.
- Offline gold reasoning data.
- Instruction substitutions and modifications.
- Cross-episode and altered-timestep claims.
- Modified instruction, observation and binding hashes.
- Invalid local records and acquisition claims.

Even a locally consistent instruction could not
obtain runtime authentication.

## CUDA Adapter Isolation

**19 CUDA adapter negative tests passed.**

The reviewed pathways included:

1. Central adapter authorization.
2. Historical direct injection.
3. Guarded inference injection.
4. Guarded temporal injection.

Three independent denial-fallback tests were
included within the 19 adapter tests.

The experiment recorded:

- Zero tested unauthorized hook-registration attempts.
- Unchanged CUDA projection output.
- Unchanged projection parameters.
- Unchanged adapter parameters.
- No unexpected forward hooks.
- No unexpected parameter gradients.

**Total Block 3 negative tests: 74 passed.**

## Scientific Interpretation

The results support fail-closed behavior for the
reviewed instruction-acquisition and adapter
interfaces under the tested conditions.

However, they do not demonstrate genuine
cryptographic instruction authentication.

The experiment did not independently verify an
instruction issuer or operate a trusted session
and persistent anti-replay cache.

Rejecting nonce and replay claims does not prove
that a functioning anti-replay mechanism exists.

The tests do not establish global PyTorch hook
enforcement or complete SmolVLA integration.

No task-success improvement or causal
reasoning-action faithfulness improvement
was measured.

## Research Gate Decision

- Local instruction consistency:
  **VERIFIED IN TESTED SCOPE**
- Acquisition negative tests: **55 PASSED**
- CUDA adapter negative tests: **19 PASSED**
- Total Block 3 negative tests: **74 PASSED**
- Independent issuer authentication: **UNVERIFIED**
- Independently managed trust anchor: **UNVERIFIED**
- Trusted session binding: **UNVERIFIED**
- Trusted instruction freshness: **UNVERIFIED**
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

## Artifact Integrity

- Experiment SHA-256: `{file_sha256(EXPERIMENT)}`
- Evidence SHA-256: `{file_sha256(EVIDENCE)}`

## Next Research Activity

Day 32 Block 4 will consolidate the acquisition
audit, fail-closed acquisition contract, CUDA
negative-path verification, and final scientific
gate decisions.

The detailed daily research report and advisor
progress summary will be generated before
the final Day 32 GitHub closure.
"""

note_path = ROOT / NOTE

require(
    not note_path.exists(),
    "Refusing to overwrite research note",
)

note_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with note_path.open("x", encoding="utf-8") as stream:
    stream.write(note.rstrip("\n") + "\n")

print("PASS: Block 3 research note saved")


section("10. VERIFY FOUR RESEARCH ARTIFACTS")

expected_status = {
    "?? " + relative
    for relative in ARTIFACTS
}

require(
    status() == expected_status,
    "Unexpected changes before staging: "
    + repr(sorted(status())),
)

for relative in sorted(ARTIFACTS):
    path = ROOT / relative

    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > 0,
        "Missing or invalid artifact: " + relative,
    )

    print("PASS:", relative)

print("PASS: exactly four Block 3 artifacts")
print("PASS: no unrelated repository modifications")


section("11. STAGE AND VALIDATE")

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

print("PASS: exactly four artifacts staged")
print("PASS: Git whitespace validation")


section("12. COMMIT BLOCK 3")

run_git(
    "commit",
    "-m",
    "Day 32 Block 3: verify CUDA acquisition boundary isolation",
)

commit = git(
    "rev-parse",
    "--short",
    "HEAD",
)

print("PASS: Block 3 committed")
print("Commit:", commit)


section("13. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD")
    == git("rev-parse", "origin/main"),
    "Git synchronization failed",
)

require(
    not status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 32 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: PENDING")
print("Commit:", commit)
print("Block 2 negative tests: 55 PASSED")
print("Block 3 negative tests: 74 PASSED")
print("Total Day 32 negative tests: 129 PASSED")
print("Tested CUDA hook-registration attempts: ZERO")
print("Independent issuer authentication: UNVERIFIED")
print("Trusted replay protection: UNVERIFIED")
print("Runtime instruction authenticity: UNVERIFIED")
print("Global adapter enforcement: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Daily reporting: PENDING AT BLOCK 4")

section("DAY 32 BLOCK 3 CLOSURE COMPLETE")
