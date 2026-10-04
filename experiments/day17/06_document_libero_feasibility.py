"""
Day 17 Block 2 — Verified feasibility documentation.

Scheduled: 2026-10-02
Actual catch-up: 2026-10-05

Documentation only. No inference, model training,
simulator actions, or dataset modifications.
"""

from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]

AUDIT = Path(
    "outputs/day17/04_libero_feasibility_audit.json"
)

GENERATION_LOG = Path(
    "outputs/day17/04_libero_feasibility_generation.txt"
)

VERIFICATION_LOG = Path(
    "outputs/day17/05_libero_feasibility_verification.txt"
)

REPORT = Path(
    "reports/datasets/day17_libero_annotation_feasibility.md"
)

NOTE = Path(
    "notes/day17_block2_libero_feasibility_interpretation.md"
)

DAILY = Path(
    "reports/daily/2026-10-02_catchup.md"
)

LEDGER = Path(
    "notes/paper1/claim_evidence_ledger.md"
)

HEADING = (
    "## Day 17 Block 2 — "
    "Independently Verified LIBERO Feasibility"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT
    )


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def sha(path):
    return hashlib.sha256(
        (ROOT / path).read_bytes()
    ).hexdigest()


def load(path):
    return json.loads(read(path))


def write_exact(path, content):
    destination = ROOT / path
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        require(
            read(path) == content,
            "Existing file differs: " + str(path),
        )
        print("Already correct:", path)
    else:
        destination.write_text(
            content, encoding="utf-8"
        )
        print("Created:", path)


def update_exact(path, original, expected):
    destination = ROOT / path
    current = read(path)

    if current == original:
        destination.write_text(
            expected, encoding="utf-8"
        )
        print("Updated:", path)
    else:
        require(
            current == expected,
            "Unexpected existing changes: " + str(path),
        )
        print("Already updated:", path)


print("=" * 74)
print("DAY 17 BLOCK 2 — RESEARCH DOCUMENTATION")
print("=" * 74)

# --------------------------------------------------
# 1. Establish exact starting Git checkpoint.
# --------------------------------------------------

require(
    git("branch", "--show-current")
    .decode().strip() == "main",
    "Unexpected branch",
)

require(
    git("rev-parse", "--short", "HEAD")
    .decode().strip() == "0526459",
    "Unexpected starting commit",
)

require(
    git("rev-parse", "--short", "origin/main")
    .decode().strip() == "0526459",
    "Local and remote-tracking commits differ",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT
    ).returncode == 0,
    "Unexpected staged changes",
)

allowed_untracked = {
    "experiments/day17/04_generate_libero_feasibility_audit.py",
    "experiments/day17/05_verify_libero_feasibility_audit.py",
    "experiments/day17/06_document_libero_feasibility.py",
    "outputs/day17/04_libero_feasibility_audit.json",
    "outputs/day17/04_libero_feasibility_generation.txt",
    "outputs/day17/05_libero_feasibility_verification.txt",
    "outputs/day17/06_libero_feasibility_documentation.txt",
    str(NOTE),
}

allowed_changes = {
    "?? " + path for path in allowed_untracked
} | {
    " M " + str(DAILY),
    " M " + str(LEDGER),
}

actual_changes = {
    entry.decode()
    for entry in git(
        "status", "--porcelain=v1",
        "--untracked-files=all", "-z"
    ).split(b"\0")
    if entry
}

require(
    actual_changes <= allowed_changes,
    "Unexpected repository changes: "
    + repr(sorted(actual_changes - allowed_changes)),
)

for required_path in (
    "experiments/day17/04_generate_libero_feasibility_audit.py",
    "experiments/day17/05_verify_libero_feasibility_audit.py",
    str(AUDIT),
    str(GENERATION_LOG),
    str(VERIFICATION_LOG),
    str(REPORT),
):
    require(
        (ROOT / required_path).is_file(),
        "Missing required research file: " + required_path,
    )

print("PASS: correct clean committed baseline")
print("PASS: Block 2 changes restricted to expected files")

# --------------------------------------------------
# 2. Recheck evidence and research boundaries.
# --------------------------------------------------

audit = load(AUDIT)

require(
    audit["schema_version"]
    == "day17_block2_libero_feasibility_v1",
    "Incorrect feasibility audit schema",
)

require(
    audit["starting_commit"] == "0526459",
    "Incorrect provenance checkpoint",
)

require(
    audit["scheduled_research_date"] == "2026-10-02",
    "Incorrect scheduled research date",
)

require(
    audit["actual_preparation_date"] == "2026-10-05",
    "Incorrect actual execution date",
)

require(
    audit["report_path"] == str(REPORT),
    "Unexpected report path",
)

require(
    sha(REPORT) == audit["report_sha256"],
    "Report fingerprint mismatch",
)

sources = audit["research_source_sha256"]

require(len(sources) == 9, "Wrong source count")

for path, expected in sources.items():
    require(
        sha(Path(path)) == expected,
        "Research source changed: " + path,
    )

require(
    audit["archived_observation_count"] == 5,
    "Wrong archived observation count",
)

require(
    len(audit["archived_observation_records"]) == 5,
    "Missing archived observation metadata",
)

for record in audit["archived_observation_records"]:
    require(
        record["has_recorded_expert_actions"] is False
        and record["has_episode_trajectory"] is False
        and record["has_reviewed_reasoning_labels"] is False,
        "Unsupported expert-data claim",
    )

scan = audit["dataset_scan"]

require(
    scan["exists"] is True,
    "Dataset-root availability changed",
)

require(
    scan["files_scanned"] == 0
    and scan["directories_scanned"] == 1
    and scan["truncated"] is False
    and not scan["scan_errors"],
    "Unexpected original dataset scan",
)

require(
    scan["demonstration_container_candidates"] == [],
    "Unexpected demonstrated dataset availability",
)

static = audit["static_task_assets"]

require(
    static["bddl_file_count_inspected"] == 10,
    "Incorrect BDDL count",
)

require(
    static["initialization_file_count_inspected"] == 20,
    "Incorrect initialization-file count",
)

require(
    audit["reasoning_fields"] == [
        "q", "e", "rho", "u", "g"
    ],
    "Incorrect five-field representation",
)

require(
    audit["gripper_intention_in_u"] is True,
    "Gripper intention separated incorrectly",
)

expected_field_states = {
    "q": "requires_manual_semantic_review",
    "e": "requires_object_grounding",
    "rho": "requires_coordinate_frame_validation",
    "u": "expert_action_ground_truth_unverified",
    "g": "requires_temporal_semantic_review",
}

for field, status in expected_field_states.items():
    require(
        audit["field_assessment"][field]["status"] == status,
        "Incorrect field feasibility: " + field,
    )

for field in (
    "expert_demonstrations_verified",
    "real_semantic_annotations_verified",
    "episode_safe_splits_verified",
    "independent_verification_completed",
):
    require(
        audit[field] is False,
        "Premature research claim: " + field,
    )

require(
    audit["real_annotations_accepted"] == 0,
    "Unsupported accepted annotation count",
)

gates = audit["training_readiness_gates"]

require(
    len(gates) == 7
    and all(
        status == "unverified"
        for status in gates.values()
    ),
    "Readiness status changed",
)

for name in (
    "additional_model_inferences",
    "additional_adapter_training_steps",
    "additional_simulator_actions",
):
    require(
        type(audit[name]) is int
        and audit[name] == 0,
        "Unexpected experimental activity",
    )

print("PASS: 9/9 research source fingerprints")
print("PASS: five archived observation records")
print("PASS: ten BDDL and twenty initialization files")
print("PASS: five conservative reasoning-field assessments")
print("PASS: seven readiness gates remain unverified")

# --------------------------------------------------
# 3. Confirm preserved independent verification.
# --------------------------------------------------

require(
    "DAY 17 BLOCK 2 FEASIBILITY GENERATION: PASS"
    in read(GENERATION_LOG),
    "Audit generation log failed",
)

verification = read(VERIFICATION_LOG)

require(
    "DAY 17 BLOCK 2 INDEPENDENT VERIFICATION: PASS"
    in verification,
    "Independent verification did not pass",
)

require(
    "Independent negative tests: 45/45 PASS"
    in verification,
    "Incorrect independent negative-test count",
)

require(
    "Archived observation records: 5/5 PASS"
    in verification,
    "Archived observation checks incomplete",
)

require(
    "Research-source fingerprints: 9/9 PASS"
    in verification,
    "Source integrity verification incomplete",
)

print("PASS: 45/45 preserved independent negative tests")

# --------------------------------------------------
# 4. Preserve original university form.
# --------------------------------------------------

closure = load(Path(
    "outputs/day16/10_catchup_closure_manifest.json"
))

form = Path(closure["original_form_path"])

require(
    sha(form) == closure["original_form_sha256"],
    "Original UESTC form changed",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", str(form)],
        cwd=ROOT
    ).returncode == 0,
    "Original form is no longer ignored",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", str(REPORT)],
        cwd=ROOT
    ).returncode == 0,
    "Expected report ignore rule changed",
)

print("PASS: university form unchanged")
print("PASS: report ignore rule identified; force-add later")

# --------------------------------------------------
# 5. Create interpretation note.
# --------------------------------------------------

note = """# Day 17 Block 2 — LIBERO Feasibility Interpretation

**Scheduled research date:** October 2, 2026.

**Actual catch-up execution:** October 5, 2026.

**Starting Git commit:** `0526459`.

## Objective

Determine which available LIBERO resources can
support the proposed five-field reasoning annotation
contract without assuming an expert dataset exists.

## Observed research evidence

Five previously archived LIBERO-Spatial initial
observations were independently reconstructed.

The archives contain two RGB camera images,
end-effector position and orientation, gripper
joint positions, task instructions, and metadata.

Ten LIBERO-Spatial BDDL task files and twenty
initialization files were identified.

The inspected dataset root existed but contained
zero files. This conclusion is limited to that
location and the recorded inspection.

## Independent verification

Nine of nine historical source fingerprints
matched.

All five observation records were checked.

Forty-five of forty-five deliberately corrupted
audit cases were rejected.

The verified source audit and the Markdown
report have matching recorded fingerprints.

## Scientific interpretation

Observation availability does not demonstrate
expert demonstration availability.

Static BDDL goal descriptions are not
timestep-level semantic annotations.

Observed gripper positions are not equivalent
to independently established gripper intentions.

Object identity, spatial frame, subtask stage,
intended action, and expected outcome all
require additional task-specific validation.

There are zero independently accepted real
reasoning annotations in this work package.

All seven training-readiness gates remain
UNVERIFIED.

No new model inference, adapter training,
or simulator execution occurred.

## Research consequence

Block 3 may design a leakage-safe episode
partitioning protocol, but must not present
actual train/validation/test splits as completed
without a verified trajectory dataset.

Before real-policy adapter training, obtain
appropriate demonstrations and validate
reasoning annotations and training connectivity.

## Checkpoint state

**Block 2:** Independently verified;
final documentation and Git checkpoint pending
at the time of this note.
"""

write_exact(NOTE, note)

# --------------------------------------------------
# 6. Update the existing Day 17 daily record.
# --------------------------------------------------

original_daily = git(
    "show", "HEAD:" + str(DAILY)
).decode("utf-8")

old_block1 = (
    "**Block 1:** Independently verified; Git\n"
    "checkpoint pending."
)

new_block1 = (
    "**Block 1:** Independently verified and committed\n"
    "as `0526459`."
)

require(
    original_daily.count(old_block1) == 1,
    "Original Block 1 status differs",
)

daily_base = original_daily.replace(
    old_block1, new_block1
)

old_remaining = (
    "## Remaining Scheduled Research Blocks\n\n"
    "Block 2: LIBERO dataset and annotation feasibility.\n\n"
    "Block 3: Trajectory-level leakage-safe split design.\n\n"
    "Block 4: Consolidated research verification,\n"
    "daily documentation, and final checkpoint.\n\n"
    "These blocks are planned, not completed.\n"
)

require(
    daily_base.endswith(old_remaining),
    "Original remaining-block description differs",
)

block2_daily = """## Block 2 — LIBERO Dataset and Annotation Feasibility

**Actual execution:** October 5, 2026.

Confirmed that the existing research workspace
contains LIBERO source assets and archived
LIBERO-Spatial observations.

Inspected five genuine archived initial states,
ten BDDL files, and twenty initialization files.

The inspected dataset directory contained no
demonstration files. This does not establish
that demonstrations are absent elsewhere.

All five reasoning fields were assessed against
available evidence and outstanding requirements.

Independent verification established:

- 9/9 research-source fingerprints matched.
- 5/5 archived observation records checked.
- 45/45 deliberately corrupted cases rejected.
- No verified expert demonstration trajectories.
- No accepted real semantic reasoning annotations.

All seven training-readiness gates remain unverified.

Additional model inference: 0.
Additional adapter training: 0.
Additional simulator actions: 0.

The original university Word form remains unchanged.

**Block 2 status:** Independently verified;
Git checkpoint pending.

## Remaining Scheduled Research Blocks

Block 3: Trajectory-level leakage-safe split design.

Block 4: Consolidated research verification,
daily documentation, and final checkpoint.

Blocks 3 and 4 are planned, not completed.
"""

expected_daily = (
    daily_base[:-len(old_remaining)]
    + block2_daily
)

update_exact(
    DAILY, original_daily, expected_daily
)

# --------------------------------------------------
# 7. Update the claim-evidence ledger once.
# --------------------------------------------------

original_ledger = git(
    "show", "HEAD:" + str(LEDGER)
).decode("utf-8")

require(
    HEADING not in original_ledger,
    "Block 2 ledger entry already committed",
)

section = f"""{HEADING}

**Scheduled research date:** October 2, 2026.

**Actual catch-up execution:** October 5, 2026.

**Supported claim:** Five archived LIBERO-Spatial
initial states and static task assets were examined
to assess annotation feasibility.

**Evidence sources:**
`outputs/day17/04_libero_feasibility_audit.json`

**Supervisor-facing report:**
`reports/datasets/day17_libero_annotation_feasibility.md`

**Independent verification:**
`outputs/day17/05_libero_feasibility_verification.txt`

**Results:** 9/9 source fingerprints, five inspected
observation archives, ten BDDL task files, twenty
initialization files, and 45/45 rejected negative
test cases.

**Limitations:** The inspected demonstration
directory contained zero files. The audit did not
establish any verified expert trajectory dataset,
real semantic annotation, or episode-safe split.

**Fields:** The five proposed fields
`q, e, rho, u, g` remain subject to semantic
and provenance review.

**Readiness:** All seven gates remain unverified.

**Execution:** No new pretrained inference,
adapter training, or simulator actions.
"""

expected_ledger = (
    original_ledger.rstrip("\n")
    + "\n\n"
    + section.strip()
    + "\n"
)

update_exact(
    LEDGER, original_ledger, expected_ledger
)

# --------------------------------------------------
# 8. Final source and documentation checks.
# --------------------------------------------------

require(
    read(DAILY).count(
        "## Block 2 — LIBERO Dataset and Annotation Feasibility"
    ) == 1,
    "Duplicate daily Block 2 section",
)

require(
    read(LEDGER).count(HEADING) == 1,
    "Duplicate claim-evidence entry",
)

for path, expected in sources.items():
    require(
        sha(Path(path)) == expected,
        "Historical source changed: " + path,
    )

require(
    sha(REPORT) == audit["report_sha256"],
    "Feasibility report changed",
)

require(
    sha(form) == closure["original_form_sha256"],
    "Original university form changed",
)

print()
print("PASS: Block 2 interpretation documented")
print("PASS: daily report updated without duplicate sections")
print("PASS: Block 1 committed status reconciled")
print("PASS: claim-evidence ledger updated once")
print("PASS: ignored feasibility report remains unchanged")
print("PASS: original university form unchanged")
print("PASS: no inference, training or simulation")
print("DAY 17 BLOCK 2 DOCUMENTATION: PASS")
