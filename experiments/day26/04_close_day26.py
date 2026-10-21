"""Day 26 Block 4: final evidence review and reporting closure.

No policy loading, optimization, or learned training.
"""

from pathlib import Path
import subprocess
import hashlib
import json
import ast

ROOT = Path(__file__).resolve().parents[2]

BASELINE = "db91120"
RESEARCH_DAY = 26
RESEARCH_DATE = "2026-10-24"

SCRIPT = "experiments/day26/04_close_day26.py"
EVIDENCE = "outputs/day26/04_final_gate_review.json"
NOTE = "notes/day26_block4_final_research_closure.md"
DAILY = f"reports/daily/{RESEARCH_DATE}.md"
PROGRESS = f"reports/daily/{RESEARCH_DATE}_progress.md"

ARTIFACTS = {
    SCRIPT,
    EVIDENCE,
    NOTE,
    DAILY,
    PROGRESS,
}

SOURCES = {
    "day26_block1":
        "outputs/day26/01_temporal_provenance_audit.json",
    "day26_block2":
        "outputs/day26/02_temporal_provenance_verification.json",
    "day26_block3":
        "outputs/day26/03_gpu_temporal_guard.json",
    "day25_final":
        "outputs/day25/04_final_gate_review.json",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def run_git(*args):
    subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
    )


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def load_json(relative):
    path = ROOT / relative

    require(
        path.is_file(),
        f"Required research evidence missing: {relative}"
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def write_new(relative, content):
    path = ROOT / relative

    require(
        not path.exists(),
        f"Refusing to overwrite existing artifact: {relative}"
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        content.rstrip("\n") + "\n",
        encoding="utf-8",
    )


section("DAY 26 BLOCK 4 — FINAL RESEARCH CLOSURE")

require(
    git("rev-parse", "--short", "HEAD") == BASELINE,
    "Unexpected Block 3 closing commit"
)

require(
    git("branch", "--show-current") == "main",
    "Unexpected Git branch"
)

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Local and remote-tracking branches differ"
)

require(
    git("config", "user.email") ==
    "yahyarimi01@gmail.com",
    "Unexpected Git author identity"
)

require(
    set(
        git(
            "status",
            "--porcelain",
            "--untracked-files=all",
        ).splitlines()
    ) == {"?? " + SCRIPT},
    "Unexpected changes before Block 4 closure"
)

ast.parse(
    (ROOT / SCRIPT).read_text(encoding="utf-8")
)

print("PASS: Block 3 baseline verified")
print("PASS: repository synchronized")
print("PASS: previous research files unchanged")


section("1. VERIFY DAY 26 EVIDENCE SOURCES")

for name, relative in SOURCES.items():
    require(
        (ROOT / relative).is_file(),
        f"Missing source: {name}"
    )

    print("PASS:", relative)

b1 = load_json(SOURCES["day26_block1"])
b2 = load_json(SOURCES["day26_block2"])
b3 = load_json(SOURCES["day26_block3"])
previous = load_json(SOURCES["day25_final"])

require(
    b1["research_day"] == RESEARCH_DAY
    and b1["block"] == 1,
    "Block 1 identity mismatch"
)

require(
    b2["research_day"] == RESEARCH_DAY
    and b2["block"] == 2,
    "Block 2 identity mismatch"
)

require(
    b3["research_day"] == RESEARCH_DAY
    and b3["block"] == 3,
    "Block 3 identity mismatch"
)

require(
    b1["status"] ==
    "SOURCE_LEVEL_TEMPORAL_AUDIT_PASSED",
    "Block 1 audit incomplete"
)

require(
    b2["status"] ==
    "TEMPORAL_CONSISTENCY_TESTS_PASSED",
    "Block 2 tests incomplete"
)

require(
    b3["status"] ==
    "GPU_TEMPORAL_GUARD_TESTS_PASSED",
    "Block 3 tests incomplete"
)

require(
    b1["baseline_commit"] == "a87a1de",
    "Incorrect Block 1 baseline"
)

require(
    b2["baseline_commit"] == "bcfbbf9",
    "Incorrect Block 2 baseline"
)

require(
    b3["baseline_commit"] == "290a250",
    "Incorrect Block 3 baseline"
)

print("PASS: all three research blocks independently verified")


section("2. VERIFY SOURCE-LEVEL TEMPORAL SEPARATION")

require(
    b1["current_observation_t_index_verified"] is True,
    "Current-observation indexing not verified"
)

require(
    b1["expert_action_target_slice"] == "t:t+50",
    "Unexpected action-target range"
)

require(
    b1["expert_actions_separate_training_target"] is True,
    "Expert action-target separation not established"
)

require(
    b1["inference_action_queue_exclusion_source_verified"]
    is True,
    "Policy queue exclusion evidence missing"
)

require(
    b1["offline_instruction_source_identified"] is True,
    "Offline instruction source not identified"
)

print("PASS: both cameras and robot state indexed at t")
print("PASS: expert actions identified as supervised target")
print("PASS: inference queue action-exclusion source inspected")


section("3. VERIFY SELF-ATTESTED TEMPORAL PROTOCOL")

require(
    b2["negative_tests_passed"] == 14,
    "Block 2 negative-test count mismatch"
)

require(
    b2["declared_alignment_consistent"] is True,
    "Declared timestep consistency failed"
)

require(
    b2["payload_fingerprints_consistent"] is True,
    "Payload consistency failed"
)

require(
    b2["self_attested_metadata_only"] is True,
    "Self-attestation limitation missing"
)

require(
    b2["input_source"] == "synthetic_test_tensors",
    "Block 2 input source incorrectly represented"
)

print("PASS: 14 Block 2 negative tests")
print("PASS: declared episode/timestep consistency")
print("PASS: payload-fingerprint consistency")
print("PASS: no claim of authenticated provenance")


section("4. VERIFY GPU GUARD AND PARAMETER ISOLATION")

require(
    b3["compute_device"] == "cuda",
    "Block 3 GPU execution not verified"
)

require(
    b3["gpu_details"]["cuda_available"] is True,
    "CUDA availability not verified"
)

require(
    "RTX 3050" in b3["gpu_details"]["name"],
    "Unexpected GPU device"
)

require(
    b3["negative_tests_passed"] == 14,
    "Block 3 negative-test count mismatch"
)

require(
    len(b3["negative_test_names"]) == 14,
    "Block 3 negative-test names incomplete"
)

for key in (
    "guarded_interface_denied_all_requests",
    "forged_metadata_consistency_demonstrated",
    "forged_metadata_did_not_authorize_conditioning",
    "projection_output_unchanged",
    "projection_parameters_unchanged",
    "adapter_parameters_unchanged",
    "parameter_gradients_absent",
):
    require(
        b3[key] is True,
        f"Block 3 safety assertion failed: {key}"
    )

require(
    b3["unexpected_forward_hooks"] == 0,
    "Unexpected projection forward hooks"
)

print("PASS: 14 GPU temporal-guard negative tests")
print("PASS: self-consistent forged payload remained denied")
print("PASS: projection output unchanged")
print("PASS: projection and adapter parameters unchanged")
print("PASS: no unexpected hooks or gradients")


section("5. VERIFY UNRESOLVED RESEARCH GATES")

for name, record in (
    ("Block 1", b1),
    ("Block 2", b2),
    ("Block 3", b3),
):
    require(
        record["g5_status"] == "UNVERIFIED",
        f"{name}: G5 prematurely promoted"
    )

    require(
        record["training_readiness"] is False,
        f"{name}: training prematurely authorized"
    )

    require(
        record["optimizer_steps"] == 0,
        f"{name}: unexpected optimizer steps"
    )

    require(
        record["training_performed"] is False,
        f"{name}: training incorrectly reported"
    )

for name, record, fields in (
    (
        "Block 1",
        b1,
        (
            "live_sensor_origin_authenticated",
            "live_instruction_origin_authenticated",
            "inference_timestep_synchronization_verified",
            "non_oracle_reasoning_generator_verified",
            "adapter_conditioning_authorized",
        ),
    ),
    (
        "Block 2",
        b2,
        (
            "sensor_source_authenticated",
            "actual_timestep_verified",
            "non_oracle_reasoning_generator_verified",
            "adapter_conditioning_authorized",
        ),
    ),
    (
        "Block 3",
        b3,
        (
            "actual_sensor_origin_authenticated",
            "actual_timestep_verified",
            "non_oracle_generator_verified",
            "adapter_conditioning_authorized",
            "global_prototype_hook_disabled",
            "full_smolvla_loaded",
            "native_action_loss_used",
        ),
    ),
):
    for field in fields:
        require(
            record[field] is False,
            f"{name}: unsupported claim for {field}"
        )

require(
    previous["gates"]["G5"] == "UNVERIFIED",
    "Day 25 G5 status inconsistent"
)

require(
    previous["training_readiness"] is False,
    "Day 25 training readiness inconsistent"
)

print("PASS: sensor authenticity remains UNVERIFIED")
print("PASS: real timestep provenance remains UNVERIFIED")
print("PASS: non-oracle generator remains UNVERIFIED")
print("PASS: historical direct hook remains outside new guard")
print("PASS: G5, G6, G7 remain UNVERIFIED")
print("PASS: no optimizer steps or learned training")


section("6. WRITE FINAL GATE REVIEW JSON")

source_hashes = {
    relative: sha256(ROOT / relative)
    for relative in SOURCES.values()
}

decision = {
    "research_day": 26,
    "research_date": RESEARCH_DATE,
    "starting_commit": BASELINE,
    "status": "DAY26_RESEARCH_EVIDENCE_REVIEW_PASSED",
    "completed_blocks": [1, 2, 3, 4],
    "source_level_current_t_index_verified": True,
    "expert_action_supervised_target_separation_verified": True,
    "declared_temporal_consistency_verified": True,
    "self_attested_payload_consistency_verified": True,
    "block2_negative_tests_passed": 14,
    "block3_negative_tests_passed": 14,
    "gpu_tested": True,
    "guarded_interface_denied_all_tested_requests": True,
    "self_consistent_forgery_remained_unauthorized": True,
    "tested_projection_and_adapter_integrity_verified": True,
    "sensor_origin_authenticated": False,
    "live_instruction_origin_authenticated": False,
    "actual_inference_timestep_verified": False,
    "non_oracle_reasoning_generator_verified": False,
    "global_adapter_integration_verified": False,
    "adapter_conditioning_authorized": False,
    "full_smolvla_loaded_in_day26": False,
    "learned_checkpoint_verified_in_day26": False,
    "native_action_loss_used_in_day26": False,
    "remaining_requirements": [
        "Establish trusted provenance for inference observations",
        "Establish genuine current-timestep alignment",
        "Validate available-at-inference task instructions",
        "Implement and validate a non-oracle reasoning generator",
        "Review all historical adapter-hook bypass paths",
        "Verify genuine learned checkpoint and training pipeline",
        "Complete G5, G6, and G7 prerequisites",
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

write_new(
    EVIDENCE,
    json.dumps(decision, indent=2)
)

print("PASS: final gate-review evidence saved")


section("7. WRITE DAILY RESEARCH REPORT")

daily = """# Daily Research Report — October 24, 2026

**Research Day:** 26

**Thesis:** Improving Causal Reasoning–Action Faithfulness
in Vision–Language–Action Models for Robotic Manipulation.

## Research Objective

Investigate the temporal provenance of SmolVLA policy inputs
and establish conservative safeguards against inference-time
reasoning contamination.

## Block 1 — Source-Level Temporal Audit

Inspected the existing LIBERO data-loading experiment.

Verified that:
- Agent-view camera observation is selected at timestep `t`.
- Wrist-view camera observation is selected at timestep `t`.
- End-effector state is selected at timestep `t`.
- Gripper state is selected at timestep `t`.
- Expert action targets are sliced from `t:t+50`.

Reviewed SmolVLA `predict_action_chunk`, `select_action`,
and `forward` interfaces.

**Limitation:** Static source inspection does not establish
authentic live observation origin or synchronization.

Commit: `bcfbbf9`.

## Block 2 — Temporal Consistency Protocol

Implemented `src/reasoning/temporal_provenance.py`.

The protocol:
- Associates input roles with claimed episode IDs and timesteps.
- Computes SHA-256 fingerprints of supplied input payloads.
- Rejects inconsistent episode or timestep declarations.
- Rejects altered payloads when hashes are not updated.
- Rejects unauthorized input fields and reasoning IDs.

**Result:** 14 negative tests passed.

**Limitation:** Both timestamps and payload hashes are
self-attested and can be forged together.

Commit: `290a250`.

## Block 3 — GPU Temporal Adapter Guard

Implemented `src/reasoning/temporal_adapter_guard.py`.

Executed diagnostic tests on an NVIDIA RTX 3050 GPU.

Verified that:
- The guarded interface rejected all 14 tested requests.
- Future and stale frame claims were rejected.
- Cross-episode inputs were rejected.
- Expert-action and gold-reasoning injections were rejected.
- A forged payload with matching recreated metadata remained
  unauthorized.
- Tested projection outputs remained unchanged.
- Projection and adapter parameters remained unchanged.
- No unexpected forward hooks or gradients were introduced.

**Limitation:** This guard does not globally disable the
historical direct adapter-injection mechanism.

Full SmolVLA inference was not executed during this block.

Commit: `db91120`.

## Block 4 — Evidence and Gate Review

Consolidated research evidence from all three blocks.

Confirmed that declared temporal consistency can be tested
without claiming true sensor authentication.

Generated this daily report, a concise advisor progress
summary, and the final gate-review evidence.

## Experimental Summary

| Experiment | Result |
|---|---|
| Source-level observation indexing | Verified |
| Expert action target separation | Verified |
| Temporal consistency negative tests | 14 passed |
| GPU temporal-guard negative tests | 14 passed |
| Forged self-attested metadata | Still denied |
| Tested parameter integrity | Verified |
| Real sensor authentication | Unverified |
| Actual capture timestep | Unverified |
| Non-oracle reasoning generation | Unverified |
| Global adapter integration safety | Unverified |
| Optimizer steps | 0 |
| Learned training | Not performed |

## Scientific Interpretation

The experiments establish internal input-consistency checks
and fail-closed behavior within the tested temporal adapter
interface.

They do not establish trustworthy real-time observation
provenance, a validated reasoning generator, or improvements
in robotic manipulation performance.

Ground-truth reasoning labels and future expert action
targets remain prohibited as inference-time reasoning inputs.

## Research Gates

- G1: Verified within previously documented scope.
- G2: Verified for ten approved annotations only.
- G3: Verified.
- G4: Verified.
- G5: **UNVERIFIED**.
- G6: **UNVERIFIED**.
- G7: **UNVERIFIED**.
- Training readiness: **FALSE**.
- Optimizer steps: **ZERO**.

## Next Research Direction

Define a trusted input-source contract distinguishing
dataset-origin evidence, runtime sensor capture, and
untrusted user-supplied metadata.

Then evaluate whether genuine current-observation reasoning
can be generated without access to gold labels or future
observations.

## Reproducibility

- Block 1 commit: `bcfbbf9`.
- Block 2 commit: `290a250`.
- Block 3 commit: `db91120`.
- Final closure: recorded by the Git commit containing this report.
"""

write_new(DAILY, daily)

print("PASS: detailed daily research report saved")


section("8. WRITE ADVISOR-READY PROGRESS SUMMARY")

progress = """# Research Progress — October 24, 2026

**Completed:** Audited LIBERO current-timestep data
indexing, implemented a temporal-consistency protocol,
and tested a fail-closed adapter interface on an RTX 3050 GPU.

**Experimental results:** All 14 temporal-consistency
negative tests and 14 GPU guard negative tests passed.
A forged payload with matching self-reported metadata
still failed to obtain adapter authorization.
The tested projection and adapter parameters were unchanged.

**Current limitation:** The metadata is self-attested.
Actual sensor provenance, genuine current-timestep
verification, and a validated non-oracle reasoning generator
remain unresolved. The historical direct adapter hook is
not globally disabled.

**Next research target:** Establish a trusted observation
provenance contract before attempting authorized
inference-time reasoning integration.

**Gate status:** G5/G6/G7 UNVERIFIED.
Training readiness FALSE. Optimizer steps ZERO.
"""

write_new(PROGRESS, progress)

print("PASS: advisor-ready daily progress summary saved")


section("9. WRITE BLOCK 4 RESEARCH NOTE")

note = f"""# Day 26 Block 4 — Final Research Closure

Starting commit: `{BASELINE}`.

## Verified Work

- Source-level LIBERO temporal indexing audited.
- Expert training-action target separation documented.
- Fourteen temporal consistency negative tests passed.
- Fourteen GPU adapter safety negative tests passed.
- Self-consistent forged metadata remained unauthorized.
- Tested parameters, outputs, and hooks remained unchanged.

## Final Scientific Assessment

The work supports internal consistency checks and guarded
interface isolation only.

It does not authenticate live sensor origin or genuine
physical capture time.

The existing direct prototype injection hook is not
globally restricted by the new guard.

No validated non-oracle reasoning generator was connected.

## Reports

- Daily research: `{DAILY}`
- Advisor progress: `{PROGRESS}`
- Final gate review: `{EVIDENCE}`

The Friday weekly report was completed during Day 25
and is not duplicated here.

## Gate Decision

- G5: **UNVERIFIED**
- G6: **UNVERIFIED**
- G7: **UNVERIFIED**
- Training readiness: **FALSE**
- Optimizer steps: **ZERO**
- Learned training: **NOT PERFORMED**

## Next Direction

Move from self-attested consistency toward a trusted,
source-bound observation provenance contract before
allowing inference-time reasoning conditioning.
"""

write_new(NOTE, note)

print("PASS: final research note saved")


section("10. VALIDATE AND STAGE ARTIFACTS")

current = set(
    git(
        "status",
        "--porcelain",
        "--untracked-files=all",
    ).splitlines()
)

require(
    current == {
        "?? " + relative
        for relative in ARTIFACTS
    },
    "Unexpected working-tree artifact set"
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged modifications"
)

run_git("add", "--", *sorted(ARTIFACTS))

staged = set(
    git(
        "diff",
        "--cached",
        "--name-only",
    ).splitlines()
)

require(
    staged == ARTIFACTS,
    "Staged artifact allowlist mismatch"
)

run_git("diff", "--cached", "--check")
run_git("diff", "--cached", "--stat")

print("PASS: exactly five artifacts staged")
print("PASS: Git whitespace checks passed")


section("11. COMMIT DAY 26 FINAL REPORTS")

run_git(
    "commit",
    "-m",
    "Day 26 Block 4: finalize temporal safety research and reports",
)

commit = git("rev-parse", "--short", "HEAD")

print("PASS: Day 26 final artifacts committed")
print("Commit:", commit)


section("12. PUSH TO PRIVATE GITHUB")

run_git("push", "origin", "main")

require(
    git("rev-parse", "HEAD") ==
    git("rev-parse", "origin/main"),
    "Git push synchronization failed"
)

require(
    not git("status", "--porcelain"),
    "Working tree not clean"
)

print("PASS: pushed to private GitHub")
print("PASS: HEAD equals origin/main")
print("PASS: working tree clean")


section("DAY 26 — FINAL RESEARCH STATUS")

print("Block 1: CLOSED")
print("Block 2: CLOSED")
print("Block 3: CLOSED")
print("Block 4: CLOSED")
print("Daily research report: SAVED")
print("Advisor progress update: SAVED")
print("Final gate-review evidence: SAVED")
print("Commit:", commit)
print("G5: UNVERIFIED")
print("G6: UNVERIFIED")
print("G7: UNVERIFIED")
print("Training readiness: FALSE")
print("Optimizer steps: ZERO")
print("Learned training: NO")

section("DAY 26 RESEARCH CLOSURE COMPLETE")
