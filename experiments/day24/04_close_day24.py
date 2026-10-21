"""Day 24: final evidence review, daily reporting and Git closure."""

from pathlib import Path
from collections import Counter
import subprocess
import hashlib
import json
import datetime

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "de594ba"
DATE = "2026-10-22"

SCRIPT = "experiments/day24/04_close_day24.py"
GATE = "outputs/day24/04_final_gate_review.json"
NOTE = "notes/day24_block4_final_research_closure.md"
DAILY = f"reports/daily/{DATE}.md"
PROGRESS = f"reports/daily/{DATE}_progress.md"

ARTIFACTS = {SCRIPT, GATE, NOTE, DAILY, PROGRESS}

SOURCES = {
    "block1": "outputs/day24/01_train_only_five_field_audit.json",
    "block2": "outputs/day24/02_five_field_encoder_verification.json",
    "block3": "outputs/day24/03_adapter_checkpoint_isolation.json",
    "previous_gate": "outputs/day23/07_g5_final_gate_review.json",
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


def load(path):
    return json.loads((ROOT / path).read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_new(relative, content):
    path = ROOT / relative
    require(not path.exists(), f"Refusing to overwrite {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip("\n") + "\n", encoding="utf-8")


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("DAY 24 BLOCK 4 — FINAL RESEARCH CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 baseline"
)
require(
    git("rev-parse", "HEAD") == git("rev-parse", "origin/main"),
    "Local and remote-tracking branches differ"
)
require(git("branch", "--show-current") == "main",
        "Unexpected Git branch")
require(
    set(git("status", "--porcelain", "--untracked-files=all").splitlines())
    == {"?? " + SCRIPT},
    "Unexpected working-tree changes"
)
require(git("config", "user.email") == "yahyarimi01@gmail.com",
        "Unexpected Git identity")

print("PASS: Block 3 Git baseline verified")
print("PASS: prior research committed and synchronized")


section("1. VERIFY DAY 24 EVIDENCE")

for name, relative in SOURCES.items():
    require((ROOT / relative).is_file(), f"Missing {relative}")

b1 = load(SOURCES["block1"])
b2 = load(SOURCES["block2"])
b3 = load(SOURCES["block3"])
previous = load(SOURCES["previous_gate"])

require(b1["status"] == "AUDIT_VERIFIED", "Block 1 not verified")
require(
    b2["status"] == "ENCODER_DIAGNOSTIC_TESTS_PASSED",
    "Block 2 not verified"
)
require(
    b3["status"] == "CHECKPOINT_AND_ISOLATION_DIAGNOSTICS_PASSED",
    "Block 3 not verified"
)

require(
    b1["approved_annotation_counts"]
    == {"train": 8, "validation": 1, "test": 1},
    "Approved annotation splits changed"
)
require(
    b1["five_semantic_fields"] == ["q", "e", "rho", "u", "g"],
    "Five-field semantics changed"
)
require(
    b2["vocab_sizes"] == [5, 4, 5, 6, 5],
    "Encoder vocabulary sizes changed"
)
require(
    b2["negative_tests_passed"] == 4,
    "Encoder negative tests incomplete"
)
require(
    b3["checkpoint_negative_tests_passed"] == 3,
    "Checkpoint negative tests incomplete"
)

counts = Counter(x["split"] for x in b2["records"])
require(
    counts == {"train": 8, "validation": 1, "test": 1},
    "Encoded record split mismatch"
)
require(
    all(
        record["component_masks"]["u_gripper"] is False
        for record in b2["records"]
    ),
    "Uncertain gripper incorrectly unmasked"
)

print("PASS: Blocks 1, 2, and 3 verified")
print("PASS: ten approved annotations correctly represented")
print("PASS: five-field semantics and gripper masks preserved")


section("2. VERIFY GPU, CHECKPOINTS, AND ISOLATION")

require(
    b2["compute_device"] == "cuda"
    and b3["compute_device"] == "cuda",
    "Expected CUDA diagnostic evidence"
)
require(
    b2["zero_initialized_adapter_identity"] is True,
    "Zero adapter identity not established"
)
require(
    b3["initial_checkpoint_roundtrip_verified"] is True,
    "Initial checkpoint round-trip missing"
)
require(
    b3["synthetic_checkpoint_roundtrip_verified"] is True,
    "Synthetic checkpoint round-trip missing"
)
require(
    b3["frozen_surrogate_gradient_absent"] is True,
    "Surrogate freezing failed"
)
require(
    b3["adapter_synthetic_gradient_verified"] is True,
    "Adapter synthetic gradient missing"
)
require(
    b3["learned_checkpoint_verified"] is False,
    "Incorrect learned checkpoint claim"
)
require(
    b3["full_pretrained_model_loaded"] is False,
    "Unexpected pretrained-model execution"
)

print("PASS: CUDA adapter tests")
print("PASS: initial and synthetic checkpoint round-trips")
print("PASS: surrogate parameter isolation")
print("PASS: no learned checkpoint claim")


section("3. VERIFY SAFETY AND FINAL GATE")

for name, report in [
    ("Block 1", b1),
    ("Block 2", b2),
    ("Block 3", b3),
]:
    require(report["g5_status"] == "UNVERIFIED",
            f"{name} prematurely promoted G5")
    require(report["training_readiness"] is False,
            f"{name} incorrectly approved training")
    require(report["training_performed"] is False,
            f"{name} incorrectly claims training")
    require(report["optimizer_steps"] == 0,
            f"{name} reports optimizer steps")

require(
    b2["approved_inference_input_source"] is False,
    "Incorrect non-oracle inference approval"
)
require(
    b3["approved_non_oracle_inference_source"] is False,
    "Incorrect non-oracle inference approval"
)
require(
    previous["g5_status"] == "UNVERIFIED",
    "Previous G5 decision inconsistent"
)

print("PASS: no optimizer steps or learned training")
print("PASS: non-oracle inference source still unverified")
print("PASS: G5 remains UNVERIFIED")
print("PASS: training readiness remains FALSE")


section("4. WRITE FINAL GATE-REVIEW EVIDENCE")

remaining = [
    "Validate a non-oracle reasoning source for policy conditioning",
    "Verify a genuinely learned adapter checkpoint after approved training",
    "Validate the complete training pipeline and remaining safety gates",
]

gate = {
    "research_day": 24,
    "report_date": DATE,
    "starting_commit": BASELINE,
    "completed_blocks": [1, 2, 3, 4],
    "approved_reference_count": 10,
    "split_counts": {
        "train": 8,
        "validation": 1,
        "test": 1,
    },
    "semantic_fields": ["q", "e", "rho", "u", "g"],
    "train_only_adapter_vocabulary_sizes": [5, 4, 5, 6, 5],
    "encoder_negative_tests_passed": 4,
    "checkpoint_negative_tests_passed": 3,
    "cuda_adapter_test_verified": True,
    "initial_checkpoint_roundtrip_verified": True,
    "synthetic_checkpoint_roundtrip_verified": True,
    "learned_checkpoint_verified": False,
    "approved_non_oracle_inference_source": False,
    "full_native_model_run_performed_on_day24": False,
    "remaining_requirements": remaining,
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
    "sources_sha256": {
        relative: sha256(ROOT / relative)
        for relative in SOURCES.values()
    },
}

write_new(GATE, json.dumps(gate, indent=2))

print("PASS: final gate-review evidence created")


section("5. WRITE DAILY RESEARCH REPORT")

daily = f"""# Daily Research Report — {DATE}

**Research Day:** 24
**Project:** Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation

## Objectives

Validate a five-field semantic encoder, verify adapter checkpoint
serialization and parameter isolation, and assess G5 readiness
without initiating learned training.

## Block 1 — Semantic Annotation Audit

- Verified ten researcher-approved Day 20 reference annotations.
- Confirmed TRAIN/validation/test allocation of 8/1/1.
- Preserved the five fields `(q, e, rho, u, g)`.
- Confirmed that rho and u contain internal structured components.
- Verified that uncertain gripper supervision remains masked.
- Audited TRAIN-only composite-category representations.
- Commit: `75ac493`.

## Block 2 — Semantic Encoder

- Implemented `src/reasoning/semantic_encoder.py`.
- Built deterministic TRAIN-only categorical vocabularies.
- Vocabulary sizes including `<unk>`: `(5, 4, 5, 6, 5)`.
- Encoded ten approved reference records for offline diagnostics.
- Preserved component supervision masks.
- Passed four negative and unknown-category tests.
- Executed the initialized adapter on the RTX 3050 GPU.
- Confirmed zero-initialized adapter output remained zero.
- Commit: `a104e13`.

## Block 3 — Checkpoint and Parameter Isolation

- Verified initialized adapter safetensors save/reload.
- Verified synthetic nonzero parameter save/reload.
- Passed three checkpoint negative tests.
- Confirmed frozen-surrogate gradients were absent.
- Confirmed synthetic gradients reached adapter parameters.
- Confirmed parameter values remained unchanged without updates.
- Used CUDA for the small adapter experiments.
- Commit: `de594ba`.

## Block 4 — Evidence Review

- Consolidated Blocks 1–3 experimental evidence.
- Reaffirmed the scope of completed verification.
- Preserved G5 and training-readiness restrictions.
- Prepared daily reporting and final repository closure.

## Experimental Results

| Measure | Result |
|---|---|
| Approved reference annotations | 10 |
| TRAIN / validation / test | 8 / 1 / 1 |
| Semantic fields | 5 |
| TRAIN-only vocabulary sizes | 5 / 4 / 5 / 6 / 5 |
| Encoder negative tests | 4 passed |
| Checkpoint negative tests | 3 passed |
| Initialized checkpoint round-trip | Passed |
| Synthetic checkpoint round-trip | Passed |
| Small-adapter GPU test | Passed |
| Optimizer steps | 0 |

## Issues and Limitations

- Approved gold annotations are valid offline diagnostic references,
  not an established inference-time reasoning source.
- No learned adapter checkpoint was tested.
- Full SmolVLA was not loaded during Day 24.
- Complete training-pipeline validation remains outstanding.
- No robot-performance or causal-faithfulness improvement is claimed.

## Gate Status

- G1: Verified within its previously established scope.
- G2: Verified for ten approved reference annotations only.
- G3: Verified.
- G4: Verified.
- G5: **UNVERIFIED**.
- G6: **UNVERIFIED**.
- G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.

## Next Research Day

Review the non-oracle reasoning-conditioning boundary and outstanding
G5 requirements before considering any training experiment.

## Weekly Reporting

This is Thursday, October 22, 2026. The weekly research report is
due Friday, October 23, 2026, using verified daily evidence.
"""

write_new(DAILY, daily)

print("PASS: daily research report created")
print("Report:", DAILY)


section("6. WRITE DAILY PROGRESS UPDATE")

progress = """# Today's Progress — October 22, 2026

**Research Day 24 — MSc VLA Thesis**

**Completed:** Audited the approved five-field annotations,
implemented and verified a TRAIN-only semantic encoder, and
tested adapter checkpoint serialization and parameter isolation.

**Technical result:** Ten approved references were encoded
successfully. Four encoder negative tests and three checkpoint
negative tests passed. The RTX 3050 GPU successfully executed
the small-adapter tests. Initialized and synthetic checkpoints
were restored exactly.

**Current issue:** A non-oracle source of reasoning inputs
has not been validated, and no learned adapter checkpoint
or complete training pipeline has been verified.

**Tomorrow's target:** Continue G5 verification, prioritizing
the inference-time reasoning boundary and remaining safety
requirements before any training.

**Research status:** G5 UNVERIFIED; training readiness FALSE;
zero optimizer steps.

**Git:** Block 1 `75ac493`; Block 2 `a104e13`;
Block 3 `de594ba`. Final Block 4 commit is recorded in Git.
"""

write_new(PROGRESS, progress)

print("PASS: advisor-ready daily progress update created")
print("Progress:", PROGRESS)


section("7. WRITE FINAL RESEARCH NOTE")

note = f"""# Day 24 Block 4 — Final Gate Review and Research Closure

Starting Git commit: `{BASELINE}`.

## Evidence

- Block 1: verified reference-annotation and semantic-field audit.
- Block 2: verified offline deterministic encoder and CUDA execution.
- Block 3: verified initialized and synthetic checkpoint mechanics,
  negative tests, and frozen-surrogate isolation.
- Block 4: verified consolidated gate decision and daily reports.

## Scientific Boundary

The historical adapter can consume five-field categorical IDs,
but the current gold-reference encoder is restricted to offline
diagnostics. This must not be treated as a deployment-ready
reasoning-input pipeline.

Synthetic checkpoint modification does not constitute learning.
No optimizer step, training run, or performance improvement
occurred on Day 24.

## Final Decision

- **G5: UNVERIFIED**
- **G6: UNVERIFIED**
- **G7: UNVERIFIED**
- **Training readiness: FALSE**
- **Optimizer steps: ZERO**

Daily report: `{DAILY}`.

Daily progress update: `{PROGRESS}`.

Weekly report: scheduled for Friday, October 23, 2026.
"""

write_new(NOTE, note)

print("PASS: final Block 4 research note created")


section("8. VALIDATE AND STAGE ARTIFACTS")

status = set(
    git("status", "--porcelain", "--untracked-files=all").splitlines()
)

require(
    status == {"?? " + path for path in ARTIFACTS},
    "Unexpected generated-file set: " + repr(sorted(status))
)

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git("diff", "--cached", "--name-only").splitlines()
)

require(staged == ARTIFACTS, "Staged artifact mismatch")

run_git("diff", "--cached", "--check")

print("PASS: five Block 4 artifacts validated")


section("9. COMMIT AND PUSH DAY 24")

run_git(
    "commit",
    "-m",
    "Day 24 Block 4: close research day and restore daily reports"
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

print("PASS: Day 24 research committed")
print("Commit:", commit)
print("PASS: pushed to private GitHub")
print("PASS: working tree clean")


section("DAY 24 — FINAL STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: CLOSED")
print("Daily research report: SAVED")
print("Daily progress update: SAVED")
print("Weekly report: DUE FRIDAY")
print("G5: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Learned training performed: NO")

section("DAY 24 RESEARCH CLOSURE COMPLETE")
