"""
Day 17 Block 4 — Generate consolidated research closure.

Scheduled research date: 2026-10-02
Actual catch-up date: 2026-10-05

Consolidates already verified evidence from Blocks 1–3.
Does not perform model inference, training, simulation,
or genuine demonstration dataset partitioning.
"""

from pathlib import Path
import hashlib
import json
import subprocess

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[2]

REPORT = (
    "reports/daily/"
    "2026-10-02_closure_summary.md"
)

MANIFEST = (
    "outputs/day17/"
    "10_day17_closure_manifest.json"
)

SOURCES = [
    "outputs/day16/10_catchup_closure_manifest.json",

    "outputs/day17/01_annotation_contract_manifest.json",
    "outputs/day17/02_annotation_contract_verification.txt",
    "schemas/reasoning/day17_annotation_v1.schema.json",
    "examples/day17/synthetic_annotation_fixture_v1.json",

    "outputs/day17/04_libero_feasibility_audit.json",
    "outputs/day17/05_libero_feasibility_verification.txt",
    "reports/datasets/day17_libero_annotation_feasibility.md",

    "outputs/day17/07_split_design_manifest.json",
    "outputs/day17/08_split_design_verification.txt",
    "examples/day17/synthetic_episode_groups_v1.json",
    "notes/day17_block3_trajectory_split_protocol.md",
]

LOG = "outputs/day17/10_day17_closure_generation.txt"

FIELDS = ["q", "e", "rho", "u", "g"]

BLOCK_COMMITS = {
    "block1": "0526459",
    "block2": "f11cf88",
    "block3": "9d2006e",
}

NEGATIVE_COUNTS = {
    "block1": 53,
    "block2": 45,
    "block3": 53,
    "total": 151,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    ).decode().strip()


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def sha(path):
    return hashlib.sha256(
        (ROOT / path).read_bytes()
    ).hexdigest()


def emit(path, content):
    destination = ROOT / path
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        require(
            read(path) == content,
            "Existing output differs: " + path,
        )
        print("Already correct:", path)
    else:
        destination.write_text(
            content,
            encoding="utf-8",
        )
        print("Created:", path)


print("=" * 74)
print("DAY 17 BLOCK 4 — CONSOLIDATED CLOSURE GENERATION")
print("=" * 74)

# --------------------------------------------------
# 1. Verify the starting Git checkpoint.
# --------------------------------------------------

require(
    git("branch", "--show-current") == "main",
    "Unexpected Git branch",
)

for reference in ("HEAD", "origin/main"):
    require(
        git("rev-parse", "--short", reference)
        == "9d2006e",
        "Unexpected checkpoint: " + reference,
    )

require(
    git("rev-parse", "--short", "HEAD^")
    == "f11cf88",
    "Block 3 commit ancestry differs",
)

require(
    git("rev-parse", "--short", "HEAD^^")
    == "0526459",
    "Block 2 commit ancestry differs",
)

require(
    subprocess.run(
        ["git", "diff", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected tracked modifications",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected staged changes",
)

allowed_untracked = {
    "experiments/day17/10_generate_day17_closure.py",
    REPORT,
    MANIFEST,
    LOG,
}

untracked = set(filter(
    None,
    git(
        "ls-files",
        "--others",
        "--exclude-standard",
    ).splitlines(),
))

require(
    untracked <= allowed_untracked,
    "Unexpected untracked files: "
    + repr(sorted(untracked - allowed_untracked)),
)

print("PASS: clean Block 3 committed baseline")
print("PASS: correct historical commit ancestry")

# --------------------------------------------------
# 2. Read protected research sources.
# --------------------------------------------------

require(
    len(SOURCES) == 12,
    "Unexpected protected-source inventory",
)

source_hashes = {}

for path in SOURCES:
    require(
        (ROOT / path).is_file(),
        "Missing historical source: " + path,
    )

    source_hashes[path] = sha(path)

closure = load(SOURCES[0])
block1 = load(SOURCES[1])
block2 = load(SOURCES[5])
block3 = load(SOURCES[8])

gates = closure["training_readiness_gates"]

require(
    len(gates) == 7
    and all(
        value == "unverified"
        for value in gates.values()
    ),
    "Historical training gates unexpectedly changed",
)

for index, candidate in enumerate(
    (block1, block2, block3),
    1,
):
    require(
        candidate["training_readiness_gates"] == gates,
        f"Block {index} readiness mismatch",
    )

    require(
        candidate["scheduled_research_date"]
        == "2026-10-02"
        and candidate["actual_preparation_date"]
        == "2026-10-05",
        f"Block {index} chronology mismatch",
    )

    for key in (
        "additional_model_inferences",
        "additional_adapter_training_steps",
        "additional_simulator_actions",
    ):
        require(
            type(candidate[key]) is int
            and candidate[key] == 0,
            f"Unsupported Block {index} activity: {key}",
        )

print("PASS: 12/12 source fingerprints recorded")
print("PASS: all seven training-readiness gates unverified")
print("PASS: research chronology reconciled")

# --------------------------------------------------
# 3. Block 1: annotation contract evidence.
# --------------------------------------------------

schema = load(
    "schemas/reasoning/day17_annotation_v1.schema.json"
)

annotation = load(
    "examples/day17/synthetic_annotation_fixture_v1.json"
)

Draft202012Validator.check_schema(schema)
Draft202012Validator(schema).validate(annotation)

require(
    block1["starting_commit"] == "8fe37d0",
    "Incorrect Block 1 source checkpoint",
)

require(
    block1["reasoning_fields"] == FIELDS,
    "Incorrect annotation fields",
)

require(
    block1["gripper_intention_in_u"] is True,
    "Gripper intention incorrectly separated",
)

require(
    block1["vocabulary_status"]
    == "proposed_unreviewed",
    "Unreviewed vocabulary marked verified",
)

require(
    block1["real_annotations_reviewed"] == 0
    and block1["real_annotations_accepted"] == 0,
    "Unsupported real labels",
)

require(
    block1["schema_sha256"]
    == sha(block1["schema_path"]),
    "Annotation schema hash mismatch",
)

require(
    block1["fixture_sha256"]
    == sha(block1["fixture_path"]),
    "Annotation fixture hash mismatch",
)

print("PASS: Block 1 annotation contract evidence")

# --------------------------------------------------
# 4. Block 2: observed data availability.
# --------------------------------------------------

require(
    block2["starting_commit"] == BLOCK_COMMITS["block1"],
    "Incorrect Block 2 source checkpoint",
)

require(
    block2["archived_observation_count"] == 5
    and len(block2["archived_observation_records"]) == 5,
    "Incorrect observation count",
)

require(
    block2["static_task_assets"][
        "bddl_file_count_inspected"
    ] == 10,
    "Incorrect BDDL count",
)

require(
    block2["static_task_assets"][
        "initialization_file_count_inspected"
    ] == 20,
    "Incorrect initialization count",
)

require(
    block2["dataset_scan"]["files_scanned"] == 0
    and block2["dataset_scan"]["truncated"] is False,
    "Recorded dataset scan differs",
)

require(
    block2["expert_demonstrations_verified"] is False
    and block2["real_semantic_annotations_verified"]
    is False,
    "Premature real-data claims",
)

require(
    block2["real_annotations_accepted"] == 0,
    "Unsupported real annotations",
)

require(
    block2["report_sha256"]
    == sha(block2["report_path"]),
    "LIBERO feasibility report hash changed",
)

print("PASS: Block 2 archived observations and task assets")
print("PASS: expert demonstrations remain unverified")

# --------------------------------------------------
# 5. Block 3: synthetic grouping evidence.
# --------------------------------------------------

fixture = load(
    "examples/day17/synthetic_episode_groups_v1.json"
)

require(
    block3["starting_commit"] == BLOCK_COMMITS["block2"],
    "Incorrect Block 3 source checkpoint",
)

require(
    len(fixture["records"]) == 66,
    "Incorrect synthetic timestep count",
)

require(
    len({
        row["episode_id"]
        for row in fixture["records"]
    }) == 22,
    "Incorrect synthetic episode count",
)

require(
    len(fixture["linked_groups"]) == 16,
    "Incorrect synthetic group count",
)

require(
    fixture["synthetic_group_quotas"]
    == {
        "train": 11,
        "validation": 2,
        "test": 3,
    },
    "Incorrect illustrative split quotas",
)

require(
    fixture["source_kind"]
    == "synthetic_unit_test_metadata",
    "Synthetic provenance changed",
)

for key in (
    "is_real_libero_demonstration",
    "contains_expert_actions",
    "contains_observation_pixels",
    "contains_reviewed_reasoning_labels",
):
    require(
        fixture[key] is False,
        "Synthetic fixture misrepresented",
    )

require(
    block3["actual_dataset_split_created"] is False
    and block3["expert_demonstrations_verified"] is False
    and block3["episode_safe_splits_verified"] is False,
    "Real splitting incorrectly claimed",
)

require(
    block3["real_reasoning_annotations_accepted"] == 0,
    "Real labels incorrectly claimed",
)

require(
    block3["fixture_sha256"]
    == sha(block3["fixture_path"]),
    "Split fixture fingerprint changed",
)

require(
    block3["protocol_sha256"]
    == sha(block3["protocol_path"]),
    "Split protocol fingerprint changed",
)

print("PASS: Block 3 synthetic grouping evidence")
print("PASS: no actual demonstration splits claimed")

# --------------------------------------------------
# 6. Confirm existing independent test evidence.
# --------------------------------------------------

verification_requirements = (
    (
        SOURCES[2],
        "DAY 17 BLOCK 1 INDEPENDENT VERIFICATION: PASS",
        "Negative tests: 53/53 PASS",
    ),
    (
        SOURCES[6],
        "DAY 17 BLOCK 2 INDEPENDENT VERIFICATION: PASS",
        "Independent negative tests: 45/45 PASS",
    ),
    (
        SOURCES[9],
        "DAY 17 BLOCK 3 INDEPENDENT VERIFICATION: PASS",
        "Independent negative tests: 53/53 PASS",
    ),
)

for path, success_marker, count_marker in (
    verification_requirements
):
    content = read(path)

    require(
        success_marker in content
        and count_marker in content,
        "Missing independent verification evidence: " + path,
    )

require(
    sum(
        NEGATIVE_COUNTS[key]
        for key in ("block1", "block2", "block3")
    ) == NEGATIVE_COUNTS["total"],
    "Negative-test count mismatch",
)

print("PASS: 151/151 previously recorded negative tests")

# --------------------------------------------------
# 7. Protect university form and research records.
# --------------------------------------------------

form = closure["original_form_path"]

require(
    sha(form) == closure["original_form_sha256"],
    "Original UESTC form changed",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", form],
        cwd=ROOT,
    ).returncode == 0,
    "Original Word form no longer ignored",
)

daily = read(
    "reports/daily/2026-10-02_catchup.md"
)

ledger = read(
    "notes/paper1/claim_evidence_ledger.md"
)

for heading in (
    "## Block 1 — Reasoning Annotation Contract",
    "## Block 2 — LIBERO Dataset and Annotation Feasibility",
    "## Block 3 — Trajectory-Level Leakage-Safe Split Design",
):
    require(
        daily.count(heading) == 1,
        "Missing/duplicate daily section: " + heading,
    )

for heading in (
    "## Day 17 Block 1 — Verified Annotation Contract",
    "## Day 17 Block 2 — Independently Verified LIBERO Feasibility",
    "## Day 17 Block 3 — Verified Synthetic Grouped Splitting",
):
    require(
        ledger.count(heading) == 1,
        "Missing/duplicate ledger section: " + heading,
    )

print("PASS: daily report and Paper 1 ledger preserved")
print("PASS: original university form unchanged")

# --------------------------------------------------
# 8. Supervisor-readable scientific summary.
# --------------------------------------------------

report = """# Day 17 — Consolidated Research Progress

**Thesis:** Improving Causal Reasoning–Action
Faithfulness in Vision–Language–Action Models
for Robotic Manipulation.

**Scheduled research date:** October 2, 2026.

**Actual catch-up execution:** October 5, 2026.

**Research checkpoint before closure:** `9d2006e`.

**Scope:** Annotation methodology, existing-data
feasibility, synthetic split design, and evidence audit.

## Executive summary

Day 17 established a tested methodological foundation
for a proposed five-field reasoning annotation and
trajectory-safe data preparation workflow.

The work did not establish real ground-truth reasoning
annotations, a validated LIBERO expert-demonstration
dataset, successful manipulation trajectories,
or trained reasoning-conditioned model improvements.

The five reasoning components remain:

- q: current subtask or stage.
- e: target entity.
- rho: spatial relation.
- u: action intention, including gripper intention.
- g: expected resulting state.

Gripper intention is not a sixth field.

## Block 1 — Reasoning annotation contract

A versioned JSON Schema Draft 2020-12 contract and
annotation guidelines were prepared.

The schema passed standards validation. Five valid
synthetic annotation cases passed, and 53 of 53
deliberately invalid cases were rejected.

The vocabulary remains provisional. No real LIBERO
annotation was independently accepted.

Git commit: `0526459`.

## Block 2 — LIBERO data feasibility

Five archived LIBERO-Spatial initial-state
observations were inspected.

The archives provide dual RGB camera images,
end-effector state, gripper positions, instructions,
and task/initialization metadata.

Ten static LIBERO-Spatial BDDL task files and
twenty initialization files were identified.

The inspected demonstration-data directory was
empty. This is a scoped observation and does not
prove that demonstrations are unavailable elsewhere.

Forty-five of 45 deliberate audit corruptions
were rejected.

Expert demonstration trajectories and reviewed
five-field annotation labels were not established.

Git commit: `f11cf88`.

## Block 3 — Synthetic leakage-control protocol

A grouping procedure linked records by episode
identity, source lineage, task-specific initialization
identity, duplicate family, and augmentation ancestry.

The synthetic fixture contained 66 timestep records,
22 artificial episodes, and 16 linked groups.

Independent graph reconstruction and row-order
invariance checks passed.

The illustrative 11/2/3 train/validation/test
allocation applies to groups of synthetic records
only. It does not establish real-dataset splits.

Fifty-three of 53 deliberately corrupted cases
were rejected.

Git commit: `9d2006e`.

## Consolidated independent evidence

Previously recorded independent negative tests:

- Block 1: 53/53 rejected.
- Block 2: 45/45 rejected.
- Block 3: 53/53 rejected.
- Total: 151/151 rejected.

These are structural, provenance, and integrity
tests. They are not independent robot trials,
task success rates, or measurements of learned
reasoning faithfulness.

## Remaining scientific requirements

**G1 — Field semantics: UNVERIFIED.**
The meaning of task stages, entities, spatial
relations, intentions, and expected states
requires expert review and coordinate conventions.

**G2 — Ground-truth annotations: UNVERIFIED.**
Obtain real demonstrations and independently
review a task-specific annotation sample,
including adjudication of disagreements.

**G3 — Leakage-safe real splits: UNVERIFIED.**
Audit actual episode, task, lineage, duplicate,
and augmentation identifiers before applying
the partitioning procedure.

**G4 — Native training loss: UNVERIFIED.**
Confirm that the model's authentic training
pathway can supervise the proposed conditioning.

**G5 — Parameter isolation: UNVERIFIED.**
Establish controlled trainable parameters,
frozen components, and optimization records.

**G6 — Controls and metrics: UNVERIFIED.**
Specify meaningful lexical/semantic controls,
reasoning-action faithfulness measures,
task completion and repeated-seed evaluation.

**G7 — Compute and safety: UNVERIFIED.**
Verify resource budgets, checkpoint integrity,
reproducible execution, and experiment safeguards.

No gate should be marked verified merely because
a methodological unit test passed.

## Recommended next research sequence

First, identify an authoritative and usable
LIBERO expert-demonstration source, with format,
license, task coverage, and provenance recorded.

Second, inspect episode-level observations,
expert actions, timestamps, and task identifiers
without changing the original files.

Third, validate task-specific entity grounding,
spatial coordinate frames and a human review
procedure for the five annotation fields.

Fourth, apply and independently audit leakage-safe
splits to real episode metadata.

Finally, establish native training integration,
parameter-isolation checks and controlled
robot-task evaluations before claiming model
improvement.

## Research-integrity statement

Real expert-demonstration episodes verified: 0.

Accepted real reasoning annotations: 0.

Actual demonstration dataset splits: none.

New model inference executions: 0.

New adapter optimization steps: 0.

New simulator actions: 0.

All seven training-readiness gates remain unverified.

The original UESTC midterm Word form was not
modified or submitted.

**Closure status:** This summary is a generated
research draft pending Block 4 independent
verification and final Git checkpoint.
"""

emit(REPORT, report)

# --------------------------------------------------
# 9. Immutable generation-stage closure manifest.
# --------------------------------------------------

manifest = {
    "schema_version": "day17_block4_closure_manifest_v1",
    "scheduled_research_date": "2026-10-02",
    "actual_preparation_date": "2026-10-05",
    "starting_commit": "9d2006e",
    "block_commits": BLOCK_COMMITS,
    "source_file_sha256": source_hashes,
    "negative_test_counts": NEGATIVE_COUNTS,
    "reasoning_fields": FIELDS,
    "gripper_intention_in_u": True,

    "archived_initial_observation_count": 5,
    "libero_spatial_bddl_file_count": 10,
    "libero_spatial_initialization_file_count": 20,
    "inspected_dataset_directory_file_count": 0,

    "synthetic_timestep_records": 66,
    "synthetic_episode_count": 22,
    "synthetic_linked_group_count": 16,
    "synthetic_group_quotas": {
        "train": 11,
        "validation": 2,
        "test": 3,
    },

    "verified_expert_demonstration_episodes": 0,
    "accepted_real_reasoning_annotations": 0,
    "actual_dataset_split_created": False,
    "task_success_established": False,
    "learned_faithfulness_improvement_established": False,

    "training_readiness_gates": gates,

    "additional_model_inferences": 0,
    "additional_adapter_training_steps": 0,
    "additional_simulator_actions": 0,

    "original_form_path": form,
    "original_form_sha256": closure["original_form_sha256"],

    "closure_report_path": REPORT,
    "closure_report_sha256": sha(REPORT),

    "independent_verification_completed": False,
    "git_closure_checkpoint": "pending",
}

emit(
    MANIFEST,
    json.dumps(
        manifest,
        indent=2,
        sort_keys=True,
    ) + "\n",
)

# --------------------------------------------------
# 10. Final source preservation.
# --------------------------------------------------

for path, digest in source_hashes.items():
    require(
        sha(path) == digest,
        "Historical research source changed: " + path,
    )

require(
    sha(form) == closure["original_form_sha256"],
    "University form changed during generation",
)

require(
    sha(REPORT)
    == load(MANIFEST)["closure_report_sha256"],
    "Generated report fingerprint differs",
)

print()
print("PASS: 12/12 historical source fingerprints")
print("PASS: all three research blocks reconciled")
print("PASS: 151/151 previously recorded negative tests")
print("PASS: supervisor-readable closure summary created")
print("PASS: final research limitations documented")
print("PASS: seven readiness gates remain unverified")
print("PASS: original UESTC Word form unchanged")
print("PASS: zero new inference, training or simulation")
print("DAY 17 BLOCK 4 CLOSURE GENERATION: PASS")
