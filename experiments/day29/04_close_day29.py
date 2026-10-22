"""Day 29 Block 4: evidence review, research reports, Git closure.

Consolidates previously recorded research evidence only.
No SmolVLA loading, dataset modification, or model training.
"""

from pathlib import Path
from datetime import datetime
import ast
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "c656630"

SCRIPT = "experiments/day29/04_close_day29.py"
EVIDENCE = "outputs/day29/04_final_gate_review.json"
NOTE = "notes/day29_block4_final_research_closure.md"

SOURCES = {
    "block1": "outputs/day29/01_instruction_provenance_audit.json",
    "block2": "outputs/day29/02_instruction_contract_verification.json",
    "block3": "outputs/day29/03_instruction_tensor_gpu.json",
    "previous": "outputs/day28/04_final_gate_review.json",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()


def run_git(*args):
    subprocess.run(["git", *args], cwd=ROOT, check=True)


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def read_json(relative):
    path = ROOT / relative
    require(path.is_file(), "Missing evidence: " + relative)
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(relative, content):
    path = ROOT / relative
    require(not path.exists(), "File already exists: " + relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        content.rstrip("\n") + "\n",
        encoding="utf-8",
    )


section("DAY 29 BLOCK 4 — FINAL RESEARCH CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 baseline",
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
    git("config", "user.email") == "yahyarimi01@gmail.com",
    "Unexpected Git author",
)
require(
    set(git(
        "status", "--porcelain", "--untracked-files=all"
    ).splitlines()) == {"?? " + SCRIPT},
    "Unexpected working-tree changes",
)
require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged changes",
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

print("PASS: Block 3 closing commit verified")
print("PASS: repository synchronized")
print("PASS: artifact scope verified")


section("1. LOAD AND VERIFY ALL SOURCE EVIDENCE")

b1 = read_json(SOURCES["block1"])
b2 = read_json(SOURCES["block2"])
b3 = read_json(SOURCES["block3"])
previous = read_json(SOURCES["previous"])

expected = (
    (1, b1, "5322396", "INSTRUCTION_PROVENANCE_AUDIT_PASSED"),
    (2, b2, "79845e1", "LOCAL_INSTRUCTION_CONTRACT_TESTS_PASSED"),
    (3, b3, "bc5b5d6", "INSTRUCTION_TENSOR_GPU_TESTS_PASSED"),
)

for number, record, baseline, status in expected:
    require(
        record["research_day"] == 29
        and record["block"] == number,
        f"Block {number}: incorrect identity",
    )
    require(
        record["baseline_commit"] == baseline,
        f"Block {number}: incorrect Git baseline",
    )
    require(
        record["status"] == status,
        f"Block {number}: evidence not passed",
    )
    require(
        bool(record["execution_recorded_at"]),
        f"Block {number}: execution time missing",
    )

    print(f"PASS: Block {number} evidence verified")

require(
    previous["status"] == "DAY28_EVIDENCE_REVIEW_PASSED",
    "Day 28 final gate evidence invalid",
)

print("PASS: Day 28 research baseline consistent")


section("2. VERIFY INSTRUCTION PROVENANCE AUDIT")

require(
    b1["dataset_ancestor_count"] == 8,
    "Dataset ancestor inventory differs",
)
require(
    b1["symlinked_ancestors_observed"] is False,
    "Unexpected ancestor symlink finding",
)
require(
    b1["concurrent_filesystem_mutation_eliminated"] is False,
    "Filesystem safety incorrectly promoted",
)
require(
    b1["split"] == "train"
    and b1["episode_id"] == "demo_0"
    and b1["timestep"] == 19,
    "Unexpected observation source",
)
require(
    b1["instruction_matches_offline_annotation"] is True,
    "Instruction text consistency unverified",
)
require(
    b1["observations_and_metadata_read_from_same_opened_file"]
    is True,
    "Same-source reading unverified",
)

print("PASS: eight directory ancestors inspected")
print("PASS: local source and instruction agreement")
print("PASS: observation and metadata source association")


section("3. VERIFY OBSERVATION–INSTRUCTION CONTRACT")

require(
    b2["negative_tests_passed"] == 25,
    "Expected 25 instruction-contract negative tests",
)
require(
    len(b2["negative_test_names"]) == 25
    and len(set(b2["negative_test_names"])) == 25,
    "Instruction-contract test coverage invalid",
)
require(
    b2["observation_and_metadata_same_opened_source"] is True,
    "Same-opened-source evidence missing",
)
require(
    b2["fresh_local_reread_consistent"] is True,
    "Fresh local reread inconsistent",
)
require(
    b2["forged_observation_receipt_rejected"] is True,
    "Forged observation receipt not rejected",
)
require(
    b2["forged_instruction_binding_rejected"] is True,
    "Forged instruction binding not rejected",
)

print("PASS: 25 contract negative tests verified")
print("PASS: forged observation receipts rejected")
print("PASS: forged instruction bindings rejected")


section("4. VERIFY INSTRUCTION–TENSOR CONTINUITY")

require(
    b3["negative_tests_passed"] == 21,
    "Expected 21 tensor-boundary negative tests",
)
require(
    len(b3["negative_test_names"]) == 21
    and len(set(b3["negative_test_names"])) == 21,
    "Tensor-boundary test coverage invalid",
)
require(
    b3["record_to_tensor_consistent"] is True,
    "Record-to-tensor consistency failed",
)
require(
    b3["fresh_hdf5_reread_consistent"] is True,
    "Fresh HDF5 reread inconsistent",
)
require(
    b3["task_instruction_excluded_from_observations"] is True,
    "Task instruction leaked into observation dictionary",
)

for left, right in (
    ("observation_sha256", "source_observation_sha256"),
    ("problem_info_sha256", "problem_info_sha256"),
):
    require(
        b1[left] == b3[right],
        "Block 1/3 fingerprint mismatch: " + left,
    )

for field in (
    "source_observation_sha256",
    "problem_info_sha256",
    "local_binding_sha256",
):
    require(
        b2[field] == b3[field],
        "Block 2/3 fingerprint mismatch: " + field,
    )

print("PASS: 21 tensor negative tests verified")
print("PASS: source fingerprints consistent across blocks")
print("PASS: instruction excluded from model observations")
print("PASS: local HDF5 reread and tensor continuity")


section("5. VERIFY GPU ADAPTER ISOLATION")

require(
    b3["compute_device"] == "cuda",
    "CUDA execution not confirmed",
)
require(
    b3["gpu_details"]["cuda_available"] is True,
    "CUDA unavailable in recorded experiment",
)
require(
    "RTX 3050" in b3["gpu_details"]["name"],
    "Unexpected GPU",
)
require(
    b3["guard_negative_tests_passed"] == 6,
    "Expected six GPU guard tests",
)
require(
    len(b3["guard_negative_test_names"]) == 6
    and len(set(b3["guard_negative_test_names"])) == 6,
    "GPU guard test coverage invalid",
)

for field in (
    "guard_denied_all_tested_requests",
    "projection_output_unchanged",
    "projection_parameters_unchanged",
    "adapter_parameters_unchanged",
    "parameter_gradients_absent",
):
    require(
        b3[field] is True,
        "GPU safety check failed: " + field,
    )

require(
    b3["unexpected_forward_hooks"] == 0,
    "Unexpected forward hooks",
)

print("PASS: six RTX 3050 guard tests verified")
print("PASS: tested projection output unchanged")
print("PASS: projection and adapter parameters unchanged")
print("PASS: no unexpected hooks or gradients")


section("6. VERIFY SCIENTIFIC RESTRICTIONS")

for block_number, record in ((1, b1), (2, b2), (3, b3)):
    for gate in ("G5", "G6", "G7"):
        field = gate.lower() + "_status"
        status = (
            record["gates"][gate]
            if block_number == 1
            else record[field]
        )
        require(
            status == "UNVERIFIED",
            f"Block {block_number}: {gate} promoted",
        )

    require(
        record["training_readiness"] is False,
        f"Block {block_number}: training prematurely authorized",
    )
    require(
        record["training_performed"] is False,
        f"Block {block_number}: training incorrectly reported",
    )
    require(
        record["optimizer_steps"] == 0,
        f"Block {block_number}: unexpected optimizer steps",
    )

for field in (
    "independent_dataset_authenticated",
    "physical_capture_time_verified",
    "runtime_instruction_authenticated",
    "non_oracle_reasoning_generator_verified",
    "global_adapter_integration_verified",
    "adapter_conditioning_authorized",
    "full_smolvla_loaded",
    "native_action_loss_used",
    "optimizer_created",
):
    require(
        b3[field] is False,
        "Unsupported assertion: " + field,
    )

for gate in ("G5", "G6", "G7"):
    require(
        previous["gates"][gate] == "UNVERIFIED",
        "Day 28 gate status inconsistent",
    )

print("PASS: dataset authenticity remains UNVERIFIED")
print("PASS: runtime task instruction remains UNVERIFIED")
print("PASS: non-oracle reasoning generator UNVERIFIED")
print("PASS: global adapter integration UNVERIFIED")
print("PASS: no learned training or optimizer steps")


section("7. PREPARE DAY 29 REPORTING ARTIFACTS")

executed_at = datetime.now().astimezone().isoformat()

# Use the actual date recorded by Block 3 for the Day 29
# report. Record this final closure's execution separately.
report_date = b3["execution_recorded_at"][:10]
datetime.fromisoformat(report_date)

DAILY = f"reports/daily/{report_date}_day29.md"
PROGRESS = f"reports/daily/{report_date}_day29_progress.md"

artifacts = {SCRIPT, EVIDENCE, NOTE, DAILY, PROGRESS}

for relative in artifacts - {SCRIPT}:
    require(
        not (ROOT / relative).exists(),
        "Existing report/artifact needs review: " + relative,
    )

print("Day 29 reporting date:", report_date)
print("Block 4 execution:", executed_at)
print("PASS: report paths checked; no overwrite required")


section("8. SAVE FINAL RESEARCH GATE EVIDENCE")

review = {
    "research_day": 29,
    "reporting_date": report_date,
    "closure_execution_recorded_at": executed_at,
    "starting_commit": BASELINE,
    "status": "DAY29_EVIDENCE_REVIEW_PASSED",
    "completed_blocks": [1, 2, 3, 4],
    "block_commits": {
        "block1": "79845e1",
        "block2": "bc5b5d6",
        "block3": "c656630",
    },
    "selected_split": "train",
    "selected_episode": "demo_0",
    "selected_timestep": 19,
    "dataset_ancestors_inspected": 8,
    "same_opened_source_observation_instruction_verified": True,
    "hdf5_instruction_matches_offline_reference": True,
    "local_instruction_contract_verified": True,
    "instruction_contract_negative_tests_passed": 25,
    "local_instruction_tensor_continuity_verified": True,
    "instruction_tensor_negative_tests_passed": 21,
    "gpu_guard_negative_tests_passed": 6,
    "tested_gpu": b3["gpu_details"]["name"],
    "tested_projection_and_adapter_integrity_verified": True,
    "total_block2_block3_negative_tests_passed": 52,
    "original_dataset_authenticated": False,
    "physical_capture_time_verified": False,
    "concurrent_filesystem_mutation_eliminated": False,
    "runtime_instruction_authenticated": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_integration_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded_in_day29": False,
    "learned_training_performed_in_day29": False,
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "gates": dict(previous["gates"]),
    "remaining_requirements": [
        "Independently authenticate the original dataset source",
        "Address concurrent dataset modification and substitution",
        "Establish trusted runtime task-instruction acquisition",
        "Verify source-to-model continuity during actual inference",
        "Implement a legitimate non-oracle reasoning generator",
        "Audit and close historical direct adapter-hook bypasses",
        "Verify genuinely learned checkpoint roundtrip",
        "Complete outstanding G5/G6/G7 gate requirements",
    ],
    "source_evidence_sha256": {
        relative: fingerprint(ROOT / relative)
        for relative in SOURCES.values()
    },
}

write_new(EVIDENCE, json.dumps(review, indent=2))

print("PASS: final Day 29 gate review saved")


section("9. SAVE DETAILED DAILY RESEARCH REPORT")

daily = f"""# Day 29 — MSc Thesis Research Report

**Reporting date:** {report_date}

**Final closure executed:** {executed_at}

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Research Objective

Establish and test a controlled local consistency contract
linking current LIBERO-Spatial observations, task-instruction
metadata and model-ready tensors.

Keep unverified reasoning conditioning disabled and prevent
expert actions, future observations and gold reasoning from
entering the inference observation boundary.

## Block 1 — Instruction Provenance Audit

Examined the dataset source, directory ancestors, source
receipts and task-instruction metadata.

Verified:

- Eight directory ancestors inspected without observed symlinks.
- Dataset device/inode consistency with Day 28 evidence.
- Actual TRAIN episode `demo_0`, timestep `19`.
- Observation and instruction metadata from one opened source.
- HDF5 language instruction matching the approved offline
  annotation text.

Scientific limitation: Matching local records do not establish
independent dataset or runtime instruction authenticity.

**Git commit:** `79845e1`

## Block 2 — Observation–Instruction Consistency Contract

Implemented:

`src/reasoning/bound_instruction_contract.py`

The contract associates observations, separately audited
instruction metadata, an opened-file receipt and a local
binding fingerprint.

A fresh descriptor-bound HDF5 read is used to check
consistency.

**Experimental results:**

- 25 negative tests passed.
- Substituted instructions and camera observations rejected.
- Forged source identities and metadata rejected.
- Self-consistent forged observation/receipt rejected
  against the current local source.
- Expert-action, future-observation and gold-reasoning
  injection attempts rejected.
- Runtime instruction authorization remained denied.

**Git commit:** `bc5b5d6`

## Block 3 — Instruction–Tensor Continuity and GPU Safety

Implemented:

`src/reasoning/bound_instruction_tensor_boundary.py`

Converted real observations into:

- Agent RGB image: `[1,3,256,256]`
- Wrist RGB image: `[1,3,256,256]`
- Robot state: `[1,8]`

The instruction was kept separate from the observation
dictionary and used only as diagnostic text during the
guard tests.

**Experimental results:**

- Record-to-tensor continuity passed.
- Fresh descriptor-bound HDF5 reread passed.
- 21 negative continuity/authorization tests passed.
- Six guarded adapter tests passed on RTX 3050 CUDA.
- Tested projection outputs and parameters unchanged.
- Tested adapter parameters unchanged.
- No unexpected forward hooks or gradients.

**Git commit:** `c656630`

## Block 4 — Final Gate Review

Consolidated research evidence across Blocks 1–3.

Generated the daily research report, advisor-ready progress
summary and final gate evidence.

No additional full-model execution or training was performed.

## Summary of Experimental Evidence

| Research verification | Result |
|---|---|
| Dataset ancestor audit | 8 inspected |
| Local instruction agreement | Verified |
| Observation–instruction negative tests | 25 passed |
| Instruction–tensor negative tests | 21 passed |
| GPU adapter guard tests | 6 passed |
| Tested parameter integrity | Verified |
| Dataset authenticity | Unverified |
| Physical capture time | Unverified |
| Runtime instruction provenance | Unverified |
| Non-oracle reasoning generator | Unverified |
| Global adapter integration | Unverified |
| Optimizer steps | 0 |

## Scientific Interpretation

The completed work establishes reproducible local
consistency between current LIBERO observations,
instruction metadata and model-shaped input tensors.

Fresh dataset reads provide checks against the tested
record-substitution attempts.

However, an actor capable of consistently replacing the
underlying local dataset may not be detected. Self-computed
digests are not independently trusted signatures.

The HDF5 instruction is not authenticated as an actual
runtime command.

The guarded adapter experiments establish tested interface
isolation, not global enforcement against all historical
injection hooks.

No LIBERO success-rate improvement, learned reasoning
improvement or causal reasoning–action faithfulness gain
has been demonstrated by Day 29.

## Outstanding Requirements

1. Trusted dataset source provenance.
2. Protection against concurrent source substitution.
3. Authenticated runtime task-instruction acquisition.
4. Actual full-model inference-boundary verification.
5. Non-oracle reasoning generation.
6. Global adapter enforcement and bypass review.
7. Genuine learned-checkpoint verification.
8. G5–G7 completion before model training.

## Research Gates

- G1–G4: Previous verification scope retained.
- G5: **UNVERIFIED**
- G6: **UNVERIFIED**
- G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Git Evidence

- Block 1: `79845e1`
- Block 2: `bc5b5d6`
- Block 3: `c656630`
- Block 4: Final commit containing this report.
"""

write_new(DAILY, daily)

print("PASS: detailed Day 29 research report saved")


section("10. SAVE ADVISOR PROGRESS SUMMARY")

progress = f"""# MSc Thesis Progress — Day 29

**Reporting date:** {report_date}

**Research topic:** Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Completed Work

Implemented a local observation–instruction consistency
contract linking LIBERO-Spatial observations and HDF5
instruction metadata from the same descriptor-bound source.

Verified continuity from the local record to
SmolVLA-shaped image and robot-state tensors.

## Experimental Results

- 25 observation–instruction negative tests passed.
- 21 instruction–tensor negative tests passed.
- 6 GPU adapter guard tests passed.
- Tested projection output and adapter parameters unchanged.
- Expert actions and gold reasoning excluded from inference
  observation data.

## Current Limitations

Local agreement is not proof of independent dataset
authenticity or authenticated runtime task instructions.

Non-oracle reasoning generation, full SmolVLA inference
integration and global adapter safety remain unverified.

No learned training was performed.

## Next Research Direction

Develop a trusted runtime instruction boundary and assess
global adapter-hook bypass risks before attempting
reasoning-conditioned policy inference.

## Gate Status

**G5/G6/G7:** UNVERIFIED

**Training readiness:** FALSE

**Optimizer steps:** ZERO
"""

write_new(PROGRESS, progress)

print("PASS: advisor-ready progress summary saved")


section("11. SAVE BLOCK 4 RESEARCH NOTE")

note = f"""# Day 29 Block 4 — Final Research Closure

**Reporting date:** {report_date}

**Execution recorded:** {executed_at}

**Starting commit:** `{BASELINE}`

## Verified Findings

- Eight dataset directory ancestors inspected.
- Local observation/instruction text agreement verified.
- Same-opened-file observation and metadata read verified.
- 25 instruction-contract negative tests passed.
- 21 instruction–tensor negative tests passed.
- 6 GPU guard negative tests passed.
- Tested projection and adapter parameters unchanged.
- No unexpected forward hooks or gradients.

## Scope and Limitations

Results establish local source consistency only.

Original dataset acquisition, physical capture time,
trusted runtime task instructions and non-oracle reasoning
generation remain unverified.

Global adapter enforcement has not been established.

No full SmolVLA inference, optimizer steps or learned
training took place during Day 29.

## Artifacts

- `{DAILY}`
- `{PROGRESS}`
- `{EVIDENCE}`

## Gate Decision

- G5: **UNVERIFIED**
- G6: **UNVERIFIED**
- G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**

## Next Research Priority

Verify trusted runtime instruction acquisition and review
adapter-hook bypass paths before enabling any reasoning
conditioning.
"""

write_new(NOTE, note)

print("PASS: Block 4 research note saved")


section("12. VERIFY REPORTS AND RESEARCH ARTIFACTS")

for relative in sorted(artifacts):
    path = ROOT / relative

    require(
        path.is_file() and path.stat().st_size > 0,
        "Missing or empty artifact: " + relative,
    )

    if relative.endswith(".md"):
        content = path.read_text(encoding="utf-8")

        require(
            "UNVERIFIED" in content,
            "Research gate restrictions missing: " + relative,
        )

        require(
            "ZERO" in content or "0" in content,
            "Optimizer restriction missing: " + relative,
        )

    print("PASS:", relative)

require(
    set(git(
        "status", "--porcelain", "--untracked-files=all"
    ).splitlines()) ==
    {"?? " + relative for relative in artifacts},
    "Unexpected working-tree changes",
)

print("PASS: five research artifacts verified")


section("13. STAGE AND VALIDATE")

run_git("add", "--", *sorted(artifacts))

require(
    set(git(
        "diff", "--cached", "--name-only"
    ).splitlines()) == artifacts,
    "Staged artifact allowlist mismatch",
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly five artifacts staged")
print("PASS: Git whitespace checks passed")


section("14. COMMIT DAY 29 CLOSURE")

run_git(
    "commit",
    "-m",
    "Day 29 Block 4: finalize instruction provenance research",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Day 29 evidence committed")
print("Commit:", commit)


section("15. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git synchronization failed",
)

require(
    not git("status", "--porcelain"),
    "Working tree not clean",
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 29 — FINAL RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: CLOSED")
print("Daily research report: SAVED")
print("Advisor progress summary: SAVED")
print("Final gate review: SAVED")
print("Commit:", commit)
print("Instruction-contract negative tests: 25 PASSED")
print("Instruction-tensor negative tests: 21 PASSED")
print("GPU guard tests: 6 PASSED")
print("Dataset authenticity: UNVERIFIED")
print("Runtime instruction provenance: UNVERIFIED")
print("G5: UNVERIFIED")
print("G6: UNVERIFIED")
print("G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Learned training performed: NO")

section("DAY 29 RESEARCH CLOSURE COMPLETE")
