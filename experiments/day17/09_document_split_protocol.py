"""
Day 17 Block 3 — Document independently verified split design.

Scheduled research date: 2026-10-02
Actual catch-up date: 2026-10-05

Documentation only. No real-data split, model inference,
training, or simulator execution.
"""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FIXTURE = "examples/day17/synthetic_episode_groups_v1.json"
PROTOCOL = "notes/day17_block3_trajectory_split_protocol.md"
MANIFEST = "outputs/day17/07_split_design_manifest.json"
GEN_LOG = "outputs/day17/07_split_design_generation.txt"
VERIFY_LOG = "outputs/day17/08_split_design_verification.txt"

NOTE = "notes/day17_block3_split_interpretation.md"
DAILY = "reports/daily/2026-10-02_catchup.md"
LEDGER = "notes/paper1/claim_evidence_ledger.md"

HEADING = "## Day 17 Block 3 — Verified Synthetic Grouped Splitting"

SOURCES = {
    "schemas/reasoning/day17_annotation_v1.schema.json",
    "outputs/day17/04_libero_feasibility_audit.json",
    "outputs/day17/05_libero_feasibility_verification.txt",
    "reports/datasets/day17_libero_annotation_feasibility.md",
    "notes/day17_block2_libero_feasibility_interpretation.md",
    "outputs/day16/10_catchup_closure_manifest.json",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT
    )


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def sha(path):
    return hashlib.sha256(
        (ROOT / path).read_bytes()
    ).hexdigest()


def write_once(path, content):
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists():
        require(
            read(path) == content,
            "Unexpected existing content: " + path,
        )
        print("Already correct:", path)
    else:
        target.write_text(content, encoding="utf-8")
        print("Created:", path)


def update_once(path, original, expected):
    current = read(path)

    if current == original:
        (ROOT / path).write_text(
            expected, encoding="utf-8"
        )
        print("Updated:", path)
    else:
        require(
            current == expected,
            "Unexpected modifications: " + path,
        )
        print("Already updated:", path)


print("=" * 72)
print("DAY 17 BLOCK 3 — RESEARCH DOCUMENTATION")
print("=" * 72)

# --------------------------------------------------
# 1. Exact starting checkpoint and file whitelist.
# --------------------------------------------------

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Unexpected branch",
)

for reference in ("HEAD", "origin/main"):
    require(
        git("rev-parse", "--short", reference)
        .decode().strip() == "f11cf88",
        "Unexpected Git checkpoint: " + reference,
    )

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Files already staged",
)

allowed_untracked = {
    "examples/day17/synthetic_episode_groups_v1.json",
    "experiments/day17/07_generate_split_protocol.py",
    "experiments/day17/08_verify_split_protocol.py",
    "experiments/day17/09_document_split_protocol.py",
    "notes/day17_block3_trajectory_split_protocol.md",
    NOTE,
    GEN_LOG,
    MANIFEST,
    VERIFY_LOG,
    "outputs/day17/09_split_design_documentation.txt",
}

allowed_status = {
    "?? " + path for path in allowed_untracked
} | {
    " M " + DAILY,
    " M " + LEDGER,
}

actual_status = {
    item.decode()
    for item in git(
        "status", "--porcelain=v1",
        "--untracked-files=all", "-z"
    ).split(b"\0")
    if item
}

require(
    actual_status <= allowed_status,
    "Unexpected repository changes: "
    + repr(sorted(actual_status - allowed_status)),
)

print("PASS: correct Block 2 committed checkpoint")
print("PASS: only expected Block 3 working files")

# --------------------------------------------------
# 2. Verify existing research evidence.
# --------------------------------------------------

manifest = load(MANIFEST)
fixture = load(FIXTURE)

audit = load(
    "outputs/day17/04_libero_feasibility_audit.json"
)

closure = load(
    "outputs/day16/10_catchup_closure_manifest.json"
)

require(
    manifest["schema_version"]
    == "day17_block3_split_design_manifest_v1",
    "Incorrect manifest version",
)

require(
    manifest["starting_commit"] == "f11cf88",
    "Incorrect source checkpoint",
)

require(
    manifest["scheduled_research_date"] == "2026-10-02"
    and manifest["actual_preparation_date"] == "2026-10-05",
    "Incorrect research chronology",
)

require(
    manifest["fixture_path"] == FIXTURE
    and manifest["fixture_sha256"] == sha(FIXTURE),
    "Fixture fingerprint mismatch",
)

require(
    manifest["protocol_path"] == PROTOCOL
    and manifest["protocol_sha256"] == sha(PROTOCOL),
    "Protocol fingerprint mismatch",
)

require(
    set(manifest["source_file_sha256"]) == SOURCES,
    "Incorrect source-file inventory",
)

for source, digest in manifest[
    "source_file_sha256"
].items():
    require(
        sha(source) == digest,
        "Source fingerprint mismatch: " + source,
    )

require(
    fixture["source_kind"]
    == "synthetic_unit_test_metadata",
    "Synthetic provenance incorrect",
)

for key in (
    "is_real_libero_demonstration",
    "contains_expert_actions",
    "contains_observation_pixels",
    "contains_reviewed_reasoning_labels",
):
    require(
        fixture[key] is False,
        "Synthetic fixture misrepresented: " + key,
    )

require(
    len(fixture["records"]) == 66,
    "Incorrect record count",
)

require(
    len({
        row["episode_id"]
        for row in fixture["records"]
    }) == 22,
    "Incorrect episode count",
)

require(
    len(fixture["linked_groups"]) == 16,
    "Incorrect linked-group count",
)

expected_quotas = {
    "train": 11,
    "validation": 2,
    "test": 3,
}

require(
    fixture["synthetic_group_quotas"]
    == manifest["synthetic_group_quotas"]
    == expected_quotas,
    "Synthetic quotas changed",
)

require(
    len(fixture["synthetic_group_assignments"]) == 16,
    "Incomplete synthetic assignments",
)

require(
    manifest["actual_dataset_split_created"] is False
    and manifest["expert_demonstrations_verified"] is False
    and manifest["episode_safe_splits_verified"] is False,
    "Premature real-dataset claim",
)

require(
    manifest["real_reasoning_annotations_accepted"] == 0,
    "Unsupported reasoning annotations",
)

require(
    manifest["independent_verification_completed"] is False,
    "Generation-stage manifest was rewritten",
)

require(
    manifest["training_readiness_gates"]
    == audit["training_readiness_gates"]
    == closure["training_readiness_gates"],
    "Historical readiness state mismatch",
)

require(
    len(manifest["training_readiness_gates"]) == 7
    and all(
        value == "unverified"
        for value in
        manifest["training_readiness_gates"].values()
    ),
    "Training-readiness gate promoted",
)

for key in (
    "additional_model_inferences",
    "additional_adapter_training_steps",
    "additional_simulator_actions",
):
    require(
        type(manifest[key]) is int
        and manifest[key] == 0,
        "Unexpected additional experiment",
    )

require(
    "DAY 17 BLOCK 3 SPLIT PROTOCOL GENERATION: PASS"
    in read(GEN_LOG),
    "Generator did not pass",
)

verification = read(VERIFY_LOG)

require(
    "DAY 17 BLOCK 3 INDEPENDENT VERIFICATION: PASS"
    in verification,
    "Independent verification did not pass",
)

require(
    "Independent negative tests: 53/53 PASS"
    in verification,
    "Negative-test evidence incomplete",
)

require(
    "Independent connected groups: 16/16 PASS"
    in verification,
    "Independent group reconstruction incomplete",
)

require(
    "Row-order independence: PASS"
    in verification,
    "Row-order invariance unverified",
)

print("PASS: 6/6 research-source fingerprints")
print("PASS: synthetic fixture and protocol fingerprints")
print("PASS: 66 records, 22 episodes, 16 linked groups")
print("PASS: independent negative tests 53/53")
print("PASS: all seven readiness gates unverified")

# --------------------------------------------------
# 3. Original UESTC document protection.
# --------------------------------------------------

form = closure["original_form_path"]

require(
    sha(form) == closure["original_form_sha256"],
    "Original university Word form changed",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", form],
        cwd=ROOT,
    ).returncode == 0,
    "Original university form no longer ignored",
)

print("PASS: original UESTC form unchanged")

# --------------------------------------------------
# 4. Research interpretation note.
# --------------------------------------------------

interpretation = """# Day 17 Block 3 — Synthetic Grouped Splitting

**Scheduled research date:** October 2, 2026.

**Actual catch-up execution:** October 5, 2026.

**Starting checkpoint:** `f11cf88`.

## Objective

Implement and independently verify a proposed
trajectory-level leakage-control procedure before
accessing a validated demonstration dataset.

## Implemented approach

A connected-component grouping protocol was
tested using synthetic timestep metadata.

Grouping relationships comprise:

- Common original episode identity.
- Shared recording or rollout lineage.
- Task-specific initialization identity.
- Declared duplicate-data family.
- Augmentation ancestry.

Grouping is transitive: related source records
must remain in the same partition.

## Independently verified evidence

The fixture contains 66 artificial timestep
records and 22 artificial episodes.

An independent graph-traversal implementation
reconstructed all 16 linked groups.

The deterministic illustration assigns eleven
groups to training, two to validation, and three
to testing.

Row-order independence passed.

All 53 deliberately corrupted negative cases
were rejected.

Six historical research-source fingerprints
matched the stored provenance manifest.

## Scientific limitations

These are synthetic unit tests, not partitions
of actual LIBERO expert demonstrations.

The synthetic allocation quotas do not establish
optimal real-dataset split proportions.

Shared initialization grouping may be overly
conservative for unrelated real demonstrations.
Its meaning must be audited before use.

The current design does not establish task-held-out
generalization, balanced task distributions,
duplicate detection performance on real data,
or independently validated episode identities.

No real expert demonstrations were partitioned,
and no real reasoning annotations were accepted.

G3 remains UNVERIFIED, as do G1, G2 and G4–G7.

Additional model inferences: zero.

Additional adapter training steps: zero.

Additional simulator actions: zero.

The original university Word form remains unchanged.

## Next research requirement

Acquire and independently audit genuine episode
identifiers, action/observation histories, lineage,
task identities, and temporal provenance before
applying the grouping protocol to real trajectories.

**Block 3:** Independently verified; Git
checkpoint pending when this note was prepared.
"""

write_once(NOTE, interpretation)

# --------------------------------------------------
# 5. Update daily research report once.
# --------------------------------------------------

original_daily = git(
    "show", "HEAD:" + DAILY
).decode("utf-8")

old_block2_status = (
    "**Block 2 status:** Independently verified;\n"
    "Git checkpoint pending."
)

new_block2_status = (
    "**Block 2 status:** Independently verified and\n"
    "committed as `f11cf88`."
)

require(
    original_daily.count(old_block2_status) == 1,
    "Original Block 2 status differs",
)

daily_base = original_daily.replace(
    old_block2_status,
    new_block2_status,
)

old_remaining = """## Remaining Scheduled Research Blocks

Block 3: Trajectory-level leakage-safe split design.

Block 4: Consolidated research verification,
daily documentation, and final checkpoint.

Blocks 3 and 4 are planned, not completed.
"""

require(
    daily_base.endswith(old_remaining),
    "Original remaining-block section differs",
)

block3_section = """## Block 3 — Trajectory-Level Leakage-Safe Split Design

**Actual execution:** October 5, 2026.

Designed a connected-component partitioning
protocol for future expert-demonstration data.

Used 66 artificial records, 22 synthetic episodes,
and 16 source-related connected groups.

The synthetic illustration produced deterministic
train/validation/test group quotas of 11/2/3.

Independent graph reconstruction and row-order
invariance passed.

All 53 deliberate negative integrity tests
were rejected and all six source fingerprints
were preserved.

No actual LIBERO expert trajectories were split.

No real reasoning annotations were accepted.

All seven training-readiness gates, including G3,
remain unverified.

No new policy inference, adapter training,
or simulator execution took place.

The original university form remains unchanged.

**Block 3 status:** Independently verified;
Git checkpoint pending.

## Remaining Scheduled Research Blocks

Block 4: Consolidated Day 17 independent
verification, research documentation, and
final Git checkpoint.

Block 4 remains pending.
"""

expected_daily = (
    daily_base[:-len(old_remaining)]
    + block3_section
)

update_once(
    DAILY,
    original_daily,
    expected_daily,
)

# --------------------------------------------------
# 6. Append Paper 1 claim-evidence entry once.
# --------------------------------------------------

original_ledger = git(
    "show", "HEAD:" + LEDGER
).decode("utf-8")

require(
    HEADING not in original_ledger,
    "Block 3 already recorded in committed ledger",
)

ledger_entry = f"""{HEADING}

**Scheduled research date:** October 2, 2026.

**Actual execution:** October 5, 2026.

**Supported claim:** A synthetic, provenance-aware
trajectory-grouping procedure was independently
reconstructed and tested.

**Fixture:** `{FIXTURE}`

**Protocol:** `{PROTOCOL}`

**Manifest:** `{MANIFEST}`

**Independent verification:** `{VERIFY_LOG}`

**Results:** 66 synthetic timestep records,
22 artificial episodes, 16 transitive groups,
deterministic illustrative group allocation
of 11/2/3, row-order independence, and 53/53
rejected deliberate corruptions.

**Limitations:** No genuine LIBERO demonstration
dataset was split; no real annotations were
adjudicated; no actual episode-safe partitions
have been validated.

**Readiness:** G1–G7 remain unverified,
including G3.

**Execution:** Zero additional model inference,
adapter training steps, or simulator actions.
"""

expected_ledger = (
    original_ledger.rstrip("\n")
    + "\n\n"
    + ledger_entry.strip()
    + "\n"
)

update_once(
    LEDGER,
    original_ledger,
    expected_ledger,
)

# --------------------------------------------------
# 7. Final preservation and idempotence checks.
# --------------------------------------------------

require(
    read(DAILY).count(
        "## Block 3 — Trajectory-Level Leakage-Safe Split Design"
    ) == 1,
    "Daily report contains duplicate Block 3 sections",
)

require(
    read(LEDGER).count(HEADING) == 1,
    "Claim-evidence ledger contains duplicate entry",
)

for source, digest in manifest[
    "source_file_sha256"
].items():
    require(
        sha(source) == digest,
        "Protected research source changed: " + source,
    )

require(
    sha(FIXTURE) == manifest["fixture_sha256"],
    "Synthetic fixture changed during documentation",
)

require(
    sha(PROTOCOL) == manifest["protocol_sha256"],
    "Split protocol changed during documentation",
)

require(
    sha(form) == closure["original_form_sha256"],
    "Original UESTC Word form changed",
)

print()
print("PASS: Block 3 interpretation documented")
print("PASS: Block 2 committed status reconciled")
print("PASS: daily research report updated once")
print("PASS: claim-evidence ledger updated once")
print("PASS: synthetic fixture and protocol unchanged")
print("PASS: no real-dataset splitting claimed")
print("PASS: original UESTC Word form unchanged")
print("PASS: no model inference, training or simulation")
print("DAY 17 BLOCK 3 DOCUMENTATION: PASS")
