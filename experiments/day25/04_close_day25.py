"""Day 25 final gate review, daily/weekly reports, and Git closure."""

from pathlib import Path
import subprocess
import hashlib
import json
import ast

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "dde0fc3"
DATE = "2026-10-23"

SCRIPT = "experiments/day25/04_close_day25.py"
EVIDENCE = "outputs/day25/04_final_gate_review.json"
NOTE = "notes/day25_block4_final_research_closure.md"
DAILY = f"reports/daily/{DATE}.md"
PROGRESS = f"reports/daily/{DATE}_progress.md"
WEEKLY = "reports/weekly/2026-10-23.md"

ARTIFACTS = {
    SCRIPT, EVIDENCE, NOTE, DAILY, PROGRESS, WEEKLY
}

SOURCES = {
    "day25_block1": "outputs/day25/01_inference_source_audit.json",
    "day25_block2": "outputs/day25/02_inference_source_boundary.json",
    "day25_block3": "outputs/day25/03_gpu_adapter_guard.json",
    "day24_gate": "outputs/day24/04_final_gate_review.json",
    "day23_gate": "outputs/day23/07_g5_final_gate_review.json",
    "day22_contract": "outputs/day22/03_reasoning_loss_integration_contract.json",
    "day21_splits": "outputs/day21/03_episode_level_split_manifest.json",
    "previous_daily": "reports/daily/2026-10-22.md",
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


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(relative, content):
    path = ROOT / relative
    require(not path.exists(), f"Refusing to overwrite: {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip("\n") + "\n", encoding="utf-8")


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 25 BLOCK 4 — FINAL RESEARCH AND REPORTING CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 commit"
)
require(
    git("branch", "--show-current") == "main",
    "Unexpected branch"
)
require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Local and remote-tracking branches differ"
)
require(
    git("config", "user.email") == "yahyarimi01@gmail.com",
    "Incorrect Git author email"
)
require(
    set(git(
        "status", "--porcelain", "--untracked-files=all"
    ).splitlines()) == {"?? " + SCRIPT},
    "Unexpected working-tree changes"
)

ast.parse((ROOT / SCRIPT).read_text(encoding="utf-8"))

print("PASS: Block 3 commit verified:", BASELINE)
print("PASS: Git repository synchronized")
print("PASS: previous research files unchanged")


section("1. VERIFY RESEARCH EVIDENCE")

for name, relative in SOURCES.items():
    require(
        (ROOT / relative).is_file(),
        f"Missing source {name}: {relative}"
    )

b1 = load(SOURCES["day25_block1"])
b2 = load(SOURCES["day25_block2"])
b3 = load(SOURCES["day25_block3"])
d24 = load(SOURCES["day24_gate"])
d23 = load(SOURCES["day23_gate"])

require(b1["audit_status"] == "PASSED", "Block 1 failed")
require(
    b2["status"] == "DENY_BY_DEFAULT_INTERFACE_TESTS_PASSED",
    "Block 2 failed"
)
require(
    b3["status"] == "GPU_GUARD_DIAGNOSTICS_PASSED",
    "Block 3 failed"
)
require(
    b1["validated_non_oracle_reasoning_generator_found"] is False,
    "Incorrect reasoning-generator claim"
)
require(
    b2["negative_tests_passed"] == 10,
    "Incomplete Block 2 negative tests"
)
require(
    b3["negative_tests_passed"] == 8,
    "Incomplete Block 3 negative tests"
)
require(
    b3["compute_device"] == "cuda",
    "CUDA execution not verified"
)
require(
    b2["adapter_conditioning_authorized"] is False,
    "Block 2 incorrectly authorized conditioning"
)
require(
    b3["adapter_conditioning_authorized"] is False,
    "Block 3 incorrectly authorized conditioning"
)
require(
    b3["guarded_interface_denied_all_requests"] is True,
    "Guarded-interface tests failed"
)
require(
    b3["direct_prototype_hook_globally_disabled"] is False,
    "Incorrect global-enforcement claim"
)

print("PASS: all three Day 25 blocks verified")
print("PASS: 10 input-boundary negative tests")
print("PASS: 8 GPU adapter-guard negative tests")
print("PASS: direct prototype hook limitation preserved")


section("2. VERIFY PARAMETER AND SAFETY CLAIMS")

for field in (
    "projection_output_unchanged",
    "projection_parameters_unchanged",
    "adapter_parameters_unchanged",
    "gradients_absent",
):
    require(b3[field] is True, f"Safety test failed: {field}")

require(
    b3["unexpected_forward_hooks"] == 0,
    "Unexpected forward hooks"
)

for name, record in [
    ("Block 1", b1),
    ("Block 2", b2),
    ("Block 3", b3),
]:
    require(
        record["g5_status"] == "UNVERIFIED",
        f"{name} prematurely promoted G5"
    )
    require(
        record["training_readiness"] is False,
        f"{name} prematurely approved training"
    )
    require(
        record["training_performed"] is False,
        f"{name} incorrectly reports training"
    )
    require(
        record["optimizer_steps"] == 0,
        f"{name} reports optimizer steps"
    )

require(
    d24["gates"]["G5"] == "UNVERIFIED",
    "Day 24 gate inconsistent"
)
require(
    d23["g5_status"] == "UNVERIFIED",
    "Day 23 gate inconsistent"
)

print("PASS: GPU test parameters and outputs unchanged")
print("PASS: zero unexpected hooks or gradients")
print("PASS: no optimizer steps or learned training")
print("PASS: G5 remains UNVERIFIED")


section("3. WRITE FINAL DAY 25 GATE EVIDENCE")

source_hashes = {
    relative: sha256(ROOT / relative)
    for relative in SOURCES.values()
}

decision = {
    "research_day": 25,
    "research_date": DATE,
    "starting_commit": BASELINE,
    "completed_blocks": [1, 2, 3, 4],
    "block1_reasoning_provenance_audit": "PASSED",
    "block2_negative_tests_passed": 10,
    "block3_negative_tests_passed": 8,
    "cuda_adapter_guard_verified": True,
    "manual_conditions_are_predictions": False,
    "non_oracle_generator_verified": False,
    "input_schema_verified": True,
    "temporal_provenance_verified": False,
    "sensor_origin_authenticated": False,
    "guarded_interface_denied_unauthorized_conditioning": True,
    "global_prototype_hook_enforcement_verified": False,
    "projection_and_adapter_parameter_integrity_verified": True,
    "full_smolvla_loaded_on_day25": False,
    "native_action_loss_run_on_day25": False,
    "learned_checkpoint_verified": False,
    "remaining_requirements": [
        "Validate a genuine non-oracle reasoning source",
        "Verify observation and instruction temporal provenance",
        "Establish authorized policy integration without bypass paths",
        "Validate genuinely learned adapter checkpoint and pipeline",
        "Complete G5, G6, and G7 gate requirements",
    ],
    "gates": {
        "G1": "VERIFIED_WITH_PREVIOUS_SCOPE",
        "G2": "VERIFIED_FOR_TEN_REFERENCE_ANNOTATIONS_ONLY",
        "G3": "VERIFIED",
        "G4": "VERIFIED",
        "G5": "UNVERIFIED",
        "G6": "UNVERIFIED",
        "G7": "UNVERIFIED",
    },
    "optimizer_steps": 0,
    "training_performed": False,
    "training_readiness": False,
    "source_sha256": source_hashes,
}

write_new(EVIDENCE, json.dumps(decision, indent=2))

print("PASS: final gate-review JSON created")


section("4. WRITE DAILY RESEARCH REPORT")

daily = """# Daily Research Report — October 23, 2026

**Research Day:** 25
**Thesis:** Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation.

## Today's Objectives

Investigate inference-time reasoning provenance, implement a
fail-closed conditioning boundary, and test GPU-based adapter
isolation without training.

## Block 1 — Reasoning-Source Provenance Audit

- Audited existing five-field reasoning interfaces.
- Distinguished manually specified task-0 reasoning controls
  from learned or observation-generated predictions.
- Located the installed SmolVLA inference implementation.
- Confirmed the historical temporary adapter injection hook.
- Did not identify a validated non-oracle reasoning generator
  within the examined modules.
- Commit: `e754530`.

## Block 2 — Inference-Source Boundary

- Implemented `src/reasoning/inference_source_boundary.py`.
- Validated candidate current-image, robot-state, and task inputs.
- Rejected unexpected keys, invalid tensors and unauthorized IDs.
- Passed ten negative tests.
- Established deny-by-default behavior when no validated
  reasoning generator is connected.
- Explicitly did not authenticate temporal or sensor provenance.
- Commit: `803629a`.

## Block 3 — GPU Adapter Safety

- Implemented `src/reasoning/inference_adapter_guard.py`.
- Executed small-projection diagnostics on RTX 3050 CUDA.
- Passed eight unauthorized-conditioning tests.
- Verified unchanged projection outputs and parameters.
- Verified unchanged adapter parameters.
- Confirmed no unexpected hooks or gradients.
- This guard does not disable direct use of the historical hook.
- Commit: `dde0fc3`.

## Block 4 — Final Gate Review

- Consolidated verified evidence from Blocks 1–3.
- Confirmed research gate restrictions.
- Prepared final JSON evidence and day-end reporting.
- Prepared the Friday weekly research report.

## Results

| Measure | Result |
|---|---|
| Input-boundary negative tests | 10 passed |
| GPU guard negative tests | 8 passed |
| CUDA small-adapter execution | Passed |
| Guarded-interface isolation | Passed |
| Parameter integrity in tested modules | Passed |
| Validated non-oracle reasoning generator | Not established |
| Full SmolVLA Day 25 run | Not performed |
| Optimizer steps | 0 |

## Issues and Limitations

- Manual reasoning controls cannot be presented as predictions.
- Gold reasoning annotations remain offline references.
- Sensor authenticity and temporal provenance are unverified.
- The new guard protects its own interface, not every possible
  direct call to the historical prototype injection hook.
- No learned checkpoint or complete training pipeline was tested.
- No improvement in task success or causal faithfulness is claimed.

## Gate Status

- G1: Verified within previously established scope.
- G2: Verified for ten approved references only.
- G3: Verified.
- G4: Verified.
- G5: UNVERIFIED.
- G6: UNVERIFIED.
- G7: UNVERIFIED.
- Training readiness: FALSE.
- Optimizer steps: ZERO.

## Next Research Target

Define a verifiable, current-observation-based reasoning-source
protocol and test its provenance before enabling adapter inputs.

## Git Evidence

- Block 1: `e754530`
- Block 2: `803629a`
- Block 3: `dde0fc3`
- Final Block 4: recorded by its Git commit.
"""

write_new(DAILY, daily)

print("PASS: detailed daily research report created")


section("5. WRITE ADVISOR-READY DAILY PROGRESS")

progress = """# Today's Progress — October 23, 2026

**Completed:** Audited existing reasoning sources, implemented a
deny-by-default inference boundary, and verified GPU-based adapter
safety using a frozen projection.

**Technical result:** Ten boundary negative tests and eight GPU
guard tests passed. Unauthorized reasoning conditioning was
rejected, and the tested outputs, parameters, and hooks remained
unchanged.

**Current issue:** No validated non-oracle reasoning generator
has been established. Temporal provenance and global integration
safety remain unverified.

**Next target:** Develop and verify a legitimate reasoning-source
protocol using only available current observations, robot state,
and task instruction.

**Gate status:** G5 UNVERIFIED; training readiness FALSE;
zero optimizer steps and no learned training.
"""

write_new(PROGRESS, progress)

print("PASS: advisor-ready daily progress update created")


section("6. WRITE FRIDAY WEEKLY RESEARCH REPORT")

weekly = """# Weekly Research Report — Week Ending October 23, 2026

**Reporting period:** October 19–23, 2026

**Thesis:** Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation.

## Executive Summary

This reporting cycle consolidated parameter-isolation evidence,
introduced a deterministic five-field semantic encoder, verified
small-adapter checkpoint mechanics, and developed fail-closed
inference safeguards.

The main research outcome is greater confidence in the tested
mechanisms and clearer identification of the remaining barriers
to valid inference-time reasoning integration.

**No optimizer-based learning or robot-performance improvement
was demonstrated.**

## 1. Research Progress

### Day 23 — Parameter Isolation and Native Gradients

- Audited the real pretrained SmolVLA parameter inventory.
- Verified parameter-freezing and optimizer-membership safeguards.
- Tested the historical diagnostic adapter against genuine
  native SmolVLA flow-matching loss.
- Observed nonzero gradients in the adapter's final projection.
- Confirmed the in-memory integrity of all 604,934,176
  pretrained parameter elements across 788 tensors.
- Preserved G5 as UNVERIFIED.
- Closing commit: `9fbcdba`.

### Day 24 — Semantic Encoding and Checkpoint Mechanics

- Verified ten approved Day 20 reference annotations:
  eight TRAIN, one validation, one test.
- Preserved the five semantic fields `(q, e, rho, u, g)`.
- Implemented TRAIN-only composite categorical vocabularies.
- Passed four encoder negative tests.
- Verified initialized and synthetic adapter checkpoint
  round-trips with three additional negative tests.
- Executed small-adapter tests on the RTX 3050 GPU.
- Kept gold-reference encoding restricted to offline diagnostics.
- Closing commit: `8b8ecd3`.

### Day 25 — Inference Provenance and Safety

- Distinguished manually written reasoning controls from
  genuine observation-generated reasoning predictions.
- Audited installed SmolVLA inference interfaces.
- Implemented the deny-by-default reasoning input boundary.
- Passed ten input-boundary negative tests.
- Implemented a guarded adapter-injection interface.
- Passed eight GPU guard safety tests.
- Confirmed tested parameter and output integrity.
- Verified that unapproved reasoning sources were not allowed
  through the new guarded interface.

## 2. Technical Deliverables

| Deliverable | Evidence |
|---|---|
| Parameter isolation review | Day 23 G5 gate report |
| Five-field encoder | `src/reasoning/semantic_encoder.py` |
| Encoder diagnostic evidence | Day 24 Block 2 JSON |
| Checkpoint diagnostics | Day 24 Block 3 JSON |
| Reasoning-source audit | Day 25 Block 1 JSON |
| Inference-source boundary | `src/reasoning/inference_source_boundary.py` |
| Guarded adapter interface | `src/reasoning/inference_adapter_guard.py` |
| GPU guard verification | Day 25 Block 3 JSON |

## 3. Main Findings

- Genuine native action-loss gradients reached the historical
  diagnostic adapter during Day 23's controlled test.
- Pretrained weights were unchanged during that experiment.
- Five-field offline reference encoding is deterministic.
- An initialized adapter and a synthetically modified adapter
  can survive exact checkpoint serialization.
- A valid input schema does not establish authentic sensor
  origin or temporal alignment.
- Manually constructed reasoning cannot be treated as a
  verified non-oracle reasoning predictor.
- The guarded interface denies unapproved reasoning inputs.
- The historical direct injection hook remains accessible
  outside the new guard.

## 4. Challenges and Limitations

- Only ten reference annotations have researcher approval.
- Gripper intentions remain masked where uncertain.
- Gold annotations cannot be used as available-at-inference
  conditioning without creating an oracle-input problem.
- No validated inference-time reasoning generator exists
  within the reviewed integration path.
- Full pipeline validation and learned checkpoint verification
  remain outstanding.
- Tests so far do not establish improved manipulation success
  or causal reasoning-action faithfulness.

## 5. Gate Assessment

| Gate | Status |
|---|---|
| G1 | Verified within previous scope |
| G2 | Verified for ten annotations only |
| G3 | Verified |
| G4 | Verified |
| G5 | UNVERIFIED |
| G6 | UNVERIFIED |
| G7 | UNVERIFIED |

**Training readiness: FALSE. Optimizer steps: ZERO.**

## 6. Figures and Experimental Outputs

- Existing JSON and terminal evidence provide reproducible
  verification results.
- No new benchmark success-rate plots or learned-training
  reward/loss curves were produced during Days 23–25.
- No such figures should be claimed without corresponding runs.

## 7. Next Research Priorities

1. Define the provenance requirements for reasoning generated
   from currently available policy inputs.
2. Test authentic current-timestep alignment and rejection
   of future/held-out information.
3. Examine full-policy integration and bypass risks.
4. Complete pending G5, G6, and G7 prerequisites before
   approving any learned training.

## Evidence and Reporting Scope

This report is grounded in the committed Day 23, Day 24,
and Day 25 experiments, plus existing Day 21–22 project
artifacts for context.

The exact wall-clock execution dates of earlier research
blocks are not inferred merely from their day numbers.
Consequently, this report should not be interpreted as a
verified per-calendar-day activity log for October 19–21.

Reference commits:
- Day 23 closure: `9fbcdba`
- Day 24 closure: `8b8ecd3`
- Day 25 Blocks 1–3: `e754530`, `803629a`, `dde0fc3`
- Day 25 final closure: see the commit containing this report.
"""

write_new(WEEKLY, weekly)

print("PASS: Friday weekly research report created")


section("7. WRITE FINAL BLOCK 4 RESEARCH NOTE")

note = f"""# Day 25 Block 4 — Final Research Closure

Starting commit: `{BASELINE}`.

## Completed

- Verified Day 25 Block 1 reasoning-source audit.
- Verified Day 25 Block 2 input-boundary tests.
- Verified Day 25 Block 3 GPU guard tests.
- Consolidated final G5 and training-readiness decisions.

## Reports Produced

- Daily research report: `{DAILY}`
- Daily advisor progress: `{PROGRESS}`
- Friday weekly research report: `{WEEKLY}`

## Scientific Decision

The new inference guard successfully rejects unauthorized
reasoning inputs within its tested interface.

It does not establish a non-oracle reasoning generator,
authenticate observation provenance, or globally disable
historical adapter injection paths.

- G5: **UNVERIFIED**
- G6: **UNVERIFIED**
- G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

The final report sources are fingerprinted in `{EVIDENCE}`.
"""

write_new(NOTE, note)

print("PASS: final research note created")


section("8. VERIFY AND STAGE EXACT ARTIFACTS")

status = set(git(
    "status", "--porcelain", "--untracked-files=all"
).splitlines())

require(
    status == {"?? " + path for path in ARTIFACTS},
    "Unexpected research files: " + repr(sorted(status))
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected pre-staged files"
)

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(git(
    "diff", "--cached", "--name-only"
).splitlines())

require(staged == ARTIFACTS, "Staged allowlist mismatch")

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: six research/report artifacts staged")
print("PASS: Git whitespace checks passed")


section("9. COMMIT AND PUSH DAY 25")

run_git(
    "commit", "-m",
    "Day 25 Block 4: close inference safety research and weekly report"
)

commit = git("rev-parse", "--short", "HEAD")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Remote synchronization failed"
)
require(
    not git("status", "--porcelain"),
    "Working tree not clean"
)

print("PASS: Day 25 research committed")
print("Commit:", commit)
print("PASS: pushed to private GitHub")
print("PASS: working tree clean")


section("DAY 25 — FINAL STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: CLOSED")
print("Daily research report: SAVED")
print("Daily progress update: SAVED")
print("Friday weekly report: SAVED")
print("G5: UNVERIFIED")
print("G6: UNVERIFIED")
print("G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Learned training performed: NO")

section("DAY 25 RESEARCH CLOSURE COMPLETE")
