"""Day 33 Block 3 — CUDA feasibility research and Git closure.

Validate recorded experiment evidence, write a research note,
and commit exactly four approved artifacts.

Does not rerun CUDA tests, load a model, create an optimizer,
or perform training.
"""

from pathlib import Path
from datetime import datetime
from hashlib import sha256
import ast
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "664d6e4"

EXPERIMENT = (
    "experiments/day33/"
    "03_verify_cuda_reasoning_feasibility.py"
)
CLOSURE = (
    "experiments/day33/"
    "03_close_cuda_reasoning_feasibility.py"
)
EVIDENCE = (
    "outputs/day33/"
    "03_cuda_reasoning_feasibility.json"
)
NOTE = (
    "notes/day33_block3_cuda_reasoning_feasibility.md"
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
        "Missing evidence: " + relative,
    )
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def digest(relative):
    h = sha256()
    with (ROOT / relative).open("rb") as stream:
        for part in iter(
            lambda: stream.read(1048576),
            b"",
        ):
            h.update(part)
    return h.hexdigest()


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 33 BLOCK 3 — CUDA RESEARCH GIT CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 2 baseline",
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
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)
require(
    git("config", "user.email") ==
    "yahyarimi01@gmail.com",
    "Unexpected Git author identity",
)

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
    "Refusing to overwrite Block 3 note",
)

for relative in (EXPERIMENT, CLOSURE):
    ast.parse(
        (ROOT / relative).read_text(encoding="utf-8")
    )

print("PASS: Block 2 commit verified")
print("PASS: repository synchronized")
print("PASS: Git author verified")
print("PASS: exactly three experimental artifacts present")
print("PASS: no unrelated changes")


section("1. VERIFY PREVIOUS RESEARCH EVIDENCE")

b1 = load_json(
    "outputs/day33/01_non_oracle_inference_audit.json"
)
b2 = load_json(
    "outputs/day33/02_non_oracle_reasoning_source.json"
)
day32 = load_json(
    "outputs/day32/04_final_gate_review.json"
)
day32_cuda = load_json(
    "outputs/day32/03_cuda_instruction_acquisition.json"
)

require(
    b1["status"] ==
    "NON_ORACLE_INFERENCE_SOURCE_AUDIT_PASSED",
    "Block 1 not closed",
)
require(
    b2["status"] ==
    "NON_ORACLE_REASONING_SOURCE_CONTRACT_TESTS_PASSED",
    "Block 2 not closed",
)
require(
    day32["status"] == "DAY32_EVIDENCE_REVIEW_PASSED",
    "Day 32 evidence incomplete",
)
require(
    b1["baseline_commit"] == "907477c",
    "Block 1 baseline mismatch",
)
require(
    b2["baseline_commit"] == "7a44601",
    "Block 2 baseline mismatch",
)
require(
    b1["tracked_python_files_inspected"] == 237,
    "Source audit inventory mismatch",
)
require(
    b2["total_negative_tests_passed"] == 83,
    "Block 2 test inventory mismatch",
)

print("PASS: Day 33 Block 1 source audit")
print("PASS: Day 33 Block 2 source contract")
print("PASS: previous 83 negative tests")
print("PASS: Day 32 final reference")


section("2. VERIFY BLOCK 3 EXPERIMENT")

report = load_json(EVIDENCE)

require(
    report["research_day"] == 33
    and report["block"] == 3,
    "Incorrect research block identity",
)
require(
    report["baseline_commit"] == BASELINE,
    "Incorrect experiment starting commit",
)
require(
    report["status"] ==
    "CUDA_REASONING_FEASIBILITY_TESTS_PASSED",
    "Block 3 experimental status invalid",
)
require(
    datetime.fromisoformat(
        report["execution_recorded_at"]
    ).tzinfo is not None,
    "Experiment timestamp lacks timezone",
)
require(
    report["compute_device"] == "cuda",
    "CUDA computation not recorded",
)

gpu = report["gpu_details"]
require(
    "RTX 3050" in gpu["name"],
    "Unexpected GPU",
)
require(
    gpu["total_mib"] > 0
    and gpu["free_mib_at_start"] >= 256,
    "CUDA memory evidence incomplete",
)

print("PASS: experiment status and timestamp")
print("GPU:", gpu["name"])
print("PASS: CUDA environment recorded")


section("3. VERIFY REAL LIBERO SOURCE CONTINUITY")

require(
    report["source_episode"] ==
    b2["source_episode"] ==
    day32_cuda["source_episode"] ==
    "demo_0",
    "Episode mismatch",
)
require(
    report["source_timestep"] ==
    b2["source_timestep"] ==
    day32_cuda["source_timestep"] ==
    19,
    "Timestep mismatch",
)

for field in (
    "instruction_sha256",
    "observation_sha256",
    "local_binding_sha256",
):
    require(
        report[field] ==
        b2[field] ==
        day32_cuda[field],
        "Source fingerprint mismatch: " + field,
    )

require(
    report["policy_tensor_sha256"] ==
    day32_cuda["policy_tensor_sha256"],
    "Policy tensor fingerprint mismatch",
)

for field in (
    "real_libero_train_observations_used",
    "fresh_hdf5_tensor_continuity_verified",
    "cuda_transfer_values_preserved",
    "local_instruction_consistency_verified",
    "local_observation_consistency_verified",
):
    require(
        report[field] is True,
        "Missing tensor continuity result: " + field,
    )

print("PASS: real LIBERO-Spatial TRAIN observation")
print("PASS: episode demo_0, timestep 19")
print("PASS: instruction and observation fingerprints")
print("PASS: local binding and policy tensor fingerprints")
print("PASS: fresh HDF5 reread continuity")
print("PASS: CUDA observation tensor values preserved")


section("4. VERIFY ISOLATED REASONING TENSOR TEST")

require(
    report["synthetic_reasoning_ids_used_for_shape_probe"]
    is True,
    "Synthetic probe flag missing",
)
require(
    report["synthetic_reasoning_ids_are_predictions"]
    is False,
    "Synthetic IDs incorrectly treated as predictions",
)
require(
    report["reasoning_ids_shape"] == [1, 5],
    "Reasoning-ID shape mismatch",
)
require(
    report["reasoning_ids_dtype"] == "torch.int64",
    "Reasoning-ID dtype mismatch",
)
require(
    report["adapter_probe_shape"] == [1, 960],
    "Adapter output shape mismatch",
)
require(
    report["projection_output_shape"] == [1, 960],
    "Projection output shape mismatch",
)
require(
    report["isolated_adapter_shape_compatibility_verified"]
    is True,
    "Adapter shape compatibility incomplete",
)
require(
    report["adapter_probe_is_full_smolvla_inference"]
    is False,
    "Adapter shape probe misclassified",
)

print("PASS: synthetic reasoning IDs [1, 5]")
print("PASS: synthetic IDs use torch.int64")
print("PASS: frozen adapter output [1, 960]")
print("PASS: frozen projection output [1, 960]")
print("PASS: no generated reasoning predictions claimed")


section("5. VERIFY SOURCE NEGATIVE-TEST INVENTORY")

source_names = report["source_negative_test_names"]

require(
    report["source_negative_tests_passed"] == 79,
    "Expected 79 source rejection tests",
)
require(
    isinstance(source_names, list)
    and len(source_names) == 79
    and len(set(source_names)) == 79,
    "Invalid source rejection test inventory",
)
require(
    set(source_names) ==
    set(b2["source_negative_test_names"]),
    "Source rejection inventory differs from Block 2",
)

print("PASS: all 79 source rejection tests")
print("PASS: exact test inventory matches Block 2")
print("PASS: offline and future inputs still rejected")


section("6. VERIFY CUDA ADAPTER TEST INVENTORY")

adapter_names = report[
    "cuda_adapter_negative_test_names"
]

expected_adapter_names = {
    "central adapter authorization denied",
    "historical direct adapter denied",
    "synthetic zero reasoning IDs denied",
    "synthetic nonzero reasoning IDs denied",
    "inference without reasoning IDs denied",
    "inference with synthetic IDs denied",
    "temporal without reasoning IDs denied",
    "temporal with synthetic IDs denied",
    "substituted instruction inference denied",
    "self-attested instruction substitution denied",
    "modified state inference denied",
    "self-attested state modification denied",
    "offline gold reasoning inference denied",
    "offline gold reasoning temporal denied",
    "self-attested session inference denied",
    "self-attested session temporal denied",
    "historical direct fallback denied",
    "inference guard fallback denied",
    "temporal guard fallback denied",
}

require(
    report["cuda_adapter_negative_tests_passed"] == 19,
    "Expected 19 CUDA adapter rejection tests",
)
require(
    isinstance(adapter_names, list)
    and len(adapter_names) == 19
    and set(adapter_names) == expected_adapter_names,
    "CUDA adapter test inventory mismatch",
)
require(
    report["independent_fallback_tests_included"] == 3,
    "Independent fallback evidence incomplete",
)
require(
    report["total_negative_tests_passed"] == 98,
    "Expected 98 total Block 3 negative tests",
)
require(
    set(report["reviewed_adapter_interfaces"]) == {
        "historical_direct",
        "inference_guard",
        "temporal_guard",
    },
    "Adapter interface list incomplete",
)

print("PASS: 19 CUDA adapter negative tests")
print("PASS: three independent fallback tests included")
print("PASS: 98 total Block 3 negative tests")


section("7. VERIFY FROZEN MODEL INTEGRITY")

require(
    report["tested_forward_hook_registration_attempts"] == 0,
    "Unexpected hook registration attempts",
)
require(
    report["unexpected_forward_hooks"] == 0,
    "Unexpected projection hooks",
)

for field in (
    "tested_projection_output_unchanged",
    "tested_projection_parameters_unchanged",
    "tested_adapter_parameters_unchanged",
    "parameter_gradients_absent",
):
    require(
        report[field] is True,
        "Missing parameter integrity result: " + field,
    )

print("PASS: projection output unchanged")
print("PASS: projection and adapter parameters unchanged")
print("PASS: zero tested hook registration attempts")
print("PASS: no unexpected gradients")


section("8. VERIFY SMOLVLA PACKAGE INSPECTION")

versions = report["package_versions"]
require(
    isinstance(versions, dict)
    and versions.get("lerobot") is not None,
    "LeRobot distribution metadata missing",
)

require(
    report["installed_interface_inventory_only"] is True,
    "Static package inspection misclassified",
)

candidate_files = report[
    "installed_smolvla_python_files"
]
inspected_files = report[
    "smolvla_static_interface_inspection"
]

require(
    isinstance(candidate_files, list)
    and isinstance(inspected_files, list),
    "Invalid package inventory",
)

require(
    all(isinstance(name, str) for name in candidate_files),
    "Invalid package candidate names",
)

require(
    len(inspected_files) <= min(len(candidate_files), 16),
    "Package inspection inventory inconsistent",
)

print("PASS: installed distribution metadata reviewed")
print("LeRobot version:", versions["lerobot"])
print(
    "SmolVLA-related Python files reported:",
    len(candidate_files),
)
print(
    "NOTE: zero matching package-metadata entries "
    "do not prove SmolVLA is unavailable."
)
print("PASS: no model checkpoint loading claimed")


section("9. VERIFY SCIENTIFIC RESTRICTIONS")

for field in (
    "non_oracle_reasoning_generator_verified",
    "generated_reasoning_verified",
    "live_causal_availability_verified",
    "oracle_free_runtime_dataflow_verified",
    "runtime_instruction_authenticated",
    "full_smolvla_integration_verified",
    "global_adapter_enforcement_verified",
    "adapter_conditioning_authorized",
    "smolvla_checkpoint_loaded",
    "full_smolvla_forward_executed",
    "policy_actions_generated",
    "reasoning_predictions_generated",
    "optimizer_created",
    "training_performed",
    "training_readiness",
    "full_smolvla_loaded",
):
    require(
        report[field] is False,
        "Unsupported research claim: " + field,
    )

require(
    report["optimizer_steps"] == 0,
    "Unexpected optimizer steps",
)

for gate in ("G5", "G6", "G7"):
    require(
        report["gates"][gate] == "UNVERIFIED",
        f"{gate} prematurely promoted",
    )

print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: full SmolVLA integration UNVERIFIED")
print("PASS: live causal availability UNVERIFIED")
print("PASS: oracle-free inference UNVERIFIED")
print("PASS: adapter conditioning DENIED")
print("PASS: G5/G6/G7 UNVERIFIED")
print("PASS: training readiness FALSE")
print("PASS: optimizer steps ZERO")


section("10. CREATE BLOCK 3 RESEARCH NOTE")

note = f"""# Day 33 Block 3 — CUDA Reasoning and SmolVLA Feasibility

**Experiment executed:** {report['execution_recorded_at']}

**Starting Git commit:** `{BASELINE}`

## Objective

Investigate isolated reasoning-tensor compatibility,
real LIBERO observation tensor continuity, and
installed SmolVLA interface metadata.

Preserve all inference-provenance and adapter
authorization restrictions.

## Experimental Environment

- GPU: **{gpu['name']}**
- GPU memory: **{gpu['total_mib']} MiB**
- Available memory at experiment start:
  **{gpu['free_mib_at_start']} MiB**
- PyTorch: **{versions.get('torch')}**
- Transformers: **{versions.get('transformers')}**
- LeRobot: **{versions.get('lerobot')}**

## Real LIBERO Observation Verification

Dataset: LIBERO-Spatial TRAIN.

- Episode: `{report['source_episode']}`
- Timestep: `{report['source_timestep']}`
- Instruction fingerprint: `{report['instruction_sha256']}`
- Observation fingerprint: `{report['observation_sha256']}`
- Local binding fingerprint: `{report['local_binding_sha256']}`
- Policy tensor fingerprint: `{report['policy_tensor_sha256']}`

The experiment verified a fresh HDF5 reread
and matching local policy tensor values after
CPU-to-CUDA transfer.

This is local continuity evidence, not proof
of live runtime instruction authentication.

## Isolated CUDA Compatibility

- Synthetic reasoning IDs: `[1, 5]`
- Reasoning-ID dtype: `torch.int64`
- Frozen projection output: `[1, 960]`
- Isolated reasoning adapter output: `[1, 960]`

All tested tensors were finite and device-compatible.

**Synthetic reasoning IDs are not generated predictions.**

The adapter output was inspected independently.
It was not injected into a SmolVLA policy.

## Negative-Path Verification

**79 reasoning-source negative tests passed.**

**19 CUDA adapter negative tests passed.**

Three independent denial-fallback tests were
included within the 19 adapter tests.

**Total Block 3 negative tests: 98 passed.**

The source rejection cases primarily verify Python
claim-validation logic. They should not be described
as GPU-specific authentication tests.

## Frozen Projection and Adapter Integrity

- Tested hook-registration attempts: **0**
- Projection output: **UNCHANGED**
- Projection parameters: **UNCHANGED**
- Adapter parameters: **UNCHANGED**
- Unexpected parameter gradients: **NONE**

These results apply only to reviewed interfaces
and tested execution paths.

## Installed SmolVLA Interface Inspection

The installed LeRobot distribution metadata
reported **{len(candidate_files)}** Python file(s)
whose listed paths contained `smolvla`.

This result does not prove SmolVLA is unavailable.
Distribution metadata may be incomplete or
may not expose all importable source files.

No SmolVLA checkpoint was loaded, no full
SmolVLA policy forward pass was executed,
and no policy action was generated.

Actual import and package-layout feasibility
requires further investigation.

## Scientific Interpretation

The experiment confirms isolated CUDA tensor-shape
compatibility for the existing adapter prototype.

It does not establish a non-oracle reasoning
generator, an oracle-free live inference pipeline,
or a functioning reasoning-conditioned policy.

No robotic performance or causal
reasoning–action faithfulness improvement
was measured.

## Research Gates

- Local LIBERO tensor continuity:
  **VERIFIED IN TESTED SCOPE**
- Isolated CUDA adapter shape compatibility:
  **VERIFIED IN TESTED SCOPE**
- Reasoning-source negative tests: **79 PASSED**
- CUDA adapter negative tests: **19 PASSED**
- Total Block 3 negative tests: **98 PASSED**
- Non-oracle reasoning generator: **UNVERIFIED**
- Live causal availability: **UNVERIFIED**
- Oracle-free runtime data flow: **UNVERIFIED**
- Runtime instruction authenticity: **UNVERIFIED**
- Full SmolVLA integration: **UNVERIFIED**
- Global adapter enforcement: **UNVERIFIED**
- Adapter conditioning: **DENIED**
- G5/G6/G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Artifact Integrity

- Experiment SHA-256: `{digest(EXPERIMENT)}`
- Structured evidence SHA-256: `{digest(EVIDENCE)}`

## Next Step

Day 33 Block 4 will consolidate all research
evidence, create the daily research report,
prepare the advisor progress summary, review
the scientific gates, and close the day.

A subsequent feasibility investigation should
inspect actual installed LeRobot package paths
and checkpoint availability without interpreting
installed metadata as a successful policy execution.
"""

note_path = ROOT / NOTE
require(
    not note_path.exists() and not note_path.is_symlink(),
    "Refusing to overwrite research note",
)

note_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with note_path.open("x", encoding="utf-8") as stream:
    stream.write(note.rstrip("\n") + "\n")

print("PASS: Block 3 research note saved")


section("11. VERIFY EXACTLY FOUR ARTIFACTS")

expected_final = {
    "?? " + relative for relative in ARTIFACTS
}

require(
    status() == expected_final,
    "Unexpected changes before Git staging: "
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

print("PASS: exactly four approved artifacts")


section("12. STAGE AND VALIDATE")

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(
    staged == ARTIFACTS,
    "Staged artifact allowlist mismatch",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly four research artifacts staged")
print("PASS: Git whitespace validation")


section("13. COMMIT BLOCK 3")

run_git(
    "commit",
    "-m",
    "Day 33 Block 3: verify CUDA reasoning feasibility",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Block 3 committed")
print("Commit:", commit)


section("14. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization failed",
)
require(
    not status(),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 33 RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: PENDING")
print("Commit:", commit)
print("Block 2 negative tests: 83 PASSED")
print("Block 3 negative tests: 98 PASSED")
print("Total Day 33 negative tests so far: 181 PASSED")
print("Isolated CUDA tensor compatibility: VERIFIED")
print("Real SmolVLA forward pass: NOT EXECUTED")
print("Non-oracle reasoning generator: UNVERIFIED")
print("Oracle-free runtime data flow: UNVERIFIED")
print("Full SmolVLA integration: UNVERIFIED")
print("Adapter conditioning: DENIED")
print("G5/G6/G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")

section("DAY 33 BLOCK 3 CLOSURE COMPLETE")
