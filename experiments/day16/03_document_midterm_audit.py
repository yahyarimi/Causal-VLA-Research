"""
Day 16 Block 1 — Research documentation.

Scheduled work: October 1, 2026.
Actually performed: October 2, 2026.

Records independently verified midterm evidence, preserves
the original Word form locally, and updates the research ledger.
"""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

AUDIT = ROOT / "outputs/day16/01_midterm_evidence_audit.json"
REPORT = ROOT / (
    "reports/midterm/2026-10-01_catchup_evidence_audit.md"
)
REVIEW = ROOT / (
    "outputs/day16/02_midterm_evidence_verification.txt"
)
FORM = ROOT / "reports/midterm/Midterm_Report_Draft.docx"

NOTE = ROOT / "notes/day16_block1_midterm_evidence_interpretation.md"
DAILY = ROOT / "reports/daily/2026-10-01_catchup.md"
LEDGER = ROOT / "notes/paper1/claim_evidence_ledger.md"
IGNORE = ROOT / ".gitignore"

LEDGER_HEADING = (
    "## Day 16 Block 1 — October 1 Catch-up Midterm Evidence"
)

IGNORE_RULE = "/reports/midterm/Midterm_Report_Draft.docx"


def require(value, message):
    if not value:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new_or_identical(path, expected):
    if path.exists():
        require(
            path.read_text(encoding="utf-8") == expected,
            "Existing file differs: " + str(path),
        )
        print("Already correct:", path.relative_to(ROOT))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(expected, encoding="utf-8")
        print("Created:", path.relative_to(ROOT))


print("=" * 72)
print("DAY 16 BLOCK 1 — DOCUMENTATION AND RESEARCH LEDGER")
print("=" * 72)

require(
    git("branch", "--show-current").decode().strip() == "main",
    "Unexpected Git branch",
)

require(
    git("rev-parse", "--short", "HEAD").decode().strip()
    == "60d5c3e",
    "Unexpected starting commit",
)

require(
    git("rev-parse", "--short", "origin/main").decode().strip()
    == "60d5c3e",
    "Unexpected remote-tracking checkpoint",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected previously staged changes",
)

allowed_status = {
    "?? experiments/day16/01_generate_midterm_evidence_audit.py",
    "?? experiments/day16/02_verify_midterm_evidence_audit.py",
    "?? experiments/day16/03_document_midterm_audit.py",
    "?? outputs/day16/01_midterm_evidence_audit.json",
    "?? outputs/day16/01_midterm_evidence_generation.txt",
    "?? outputs/day16/01_midterm_evidence_initial_failure.txt",
    "?? outputs/day16/02_midterm_evidence_verification.txt",
    "?? outputs/day16/03_documentation_check.txt",
    "?? reports/midterm/2026-10-01_catchup_evidence_audit.md",
    "?? reports/midterm/Midterm_Report_Draft.docx",
    "?? notes/day16_block1_midterm_evidence_interpretation.md",
    "?? reports/daily/2026-10-01_catchup.md",
    "?? .gitignore",
    " M .gitignore",
    " M notes/paper1/claim_evidence_ledger.md",
}

current_status = {
    item.decode()
    for item in git(
        "status", "--porcelain=v1",
        "--untracked-files=all", "-z",
    ).split(b"\0")
    if item
}

require(
    current_status <= allowed_status,
    "Unexpected repository changes: "
    + repr(sorted(current_status - allowed_status)),
)

# Verify all frozen source manifests again.
for relative, count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
):
    manifest = json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )

    fingerprints = manifest["source_file_sha256"]

    require(
        len(fingerprints) == count,
        "Unexpected historical source count",
    )

    for source, expected in fingerprints.items():
        require(
            digest(ROOT / source) == expected,
            "Historical fingerprint mismatch: " + source,
        )

    print(f"PASS: {count}/{count} frozen source fingerprints")

audit = json.loads(AUDIT.read_text(encoding="utf-8"))
review = REVIEW.read_text(encoding="utf-8")
report = REPORT.read_text(encoding="utf-8")

require(
    "DAY 16 BLOCK 1 INDEPENDENT VERIFICATION: PASS" in review,
    "Independent verification did not pass",
)

require(
    "Independent negative tests: 21/21 PASS" in review,
    "Expected negative-test outcome missing",
)

require(
    audit["form_sha256"] == digest(FORM),
    "Original UESTC Word form fingerprint mismatch",
)

require(
    audit["scheduled_research_date"] == "2026-10-01"
    and audit["catchup_preparation_date"] == "2026-10-02",
    "Incorrect actual versus scheduled research dates",
)

for source, expected_hash in audit[
    "source_file_sha256"
].items():
    require(
        digest(ROOT / source) == expected_hash,
        "Audit source fingerprint mismatch: " + source,
    )

require(
    audit["historical_comparison_rows"] == 165
    and audit["historical_paired_group_count"] == 15
    and audit["real_checkpoint_first_action_inferences"] == 11,
    "Incorrect recorded research population",
)

for field in (
    "trained_adapter_demonstrated",
    "trained_adapter_improvement_demonstrated",
    "heldout_generalization_demonstrated",
    "full_benchmark_success_demonstrated",
    "review_completed_by_this_audit",
    "official_form_submitted_by_this_audit",
):
    require(
        audit[field] is False,
        "Unsupported research or administrative status: " + field,
    )

require(
    all(
        audit[key] == 0
        for key in (
            "additional_model_inferences",
            "additional_training_steps",
            "additional_simulator_actions",
        )
    ),
    "Unrecorded experimental execution",
)

# Preserve, do not commit, the original administrative Word form.
ignore_original = (
    IGNORE.read_text(encoding="utf-8")
    if IGNORE.exists()
    else ""
)

if IGNORE_RULE not in ignore_original.splitlines():
    prefix = (
        ignore_original.rstrip("\n") + "\n\n"
        if ignore_original
        else ""
    )
    updated_ignore = (
        prefix
        + "# Keep the original UESTC midterm form local.\n"
        + IGNORE_RULE
        + "\n"
    )
    IGNORE.write_text(
        updated_ignore,
        encoding="utf-8",
    )
    print("Added narrow Word-form ignore rule")
else:
    print("Word-form ignore rule already present")

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", str(FORM.relative_to(ROOT))],
        cwd=ROOT,
    ).returncode == 0,
    "Original form is not excluded from ordinary Git staging",
)

note = """# Day 16 Block 1 — Verified UESTC Midterm Evidence Audit

**Scheduled research date:** October 1, 2026.

**Actual execution:** October 2, 2026 (catch-up).

**Starting Git commit:** `60d5c3e`.

## Research objective

Review the UESTC international graduate student midterm
evaluation form against independently verified thesis research,
identify defensible progress statements, and distinguish
research content from unverified administrative requirements.

## Completed work

- Preserved the original Word form.
- Verified eight expected university-form sections.
- Verified historical source manifests: 17/17, 12/12, and 8/8.
- Reconstructed 165 historical comparison records.
- Reconstructed 15 paired lexical-control groups.
- Recalculated four real-checkpoint action sensitivities.
- Confirmed zero-adapter and restoration identity checks.
- Rejected 21 deliberately unsupported or corrupted cases.
- Generated an evidence audit and machine-readable audit record.

## Scientific interpretation

Historical semantic and matched-length lexical-control
mean first-action L2 values are approximately 0.0459959472
and 0.0418104334, respectively.

The expected-state translation comparison changes from
approximately -0.0126433839 using three lexical controls
to +0.0053330208 after excluding 'ready gripping'.
This demonstrates sensitivity to control selection.

The real-checkpoint probe was fixed and untrained.
The synthetic categorical inputs were not independently
validated as semantically meaningful.

The separate experiments provide limited first-action
conditioning evidence, not a trained causal-faithfulness
improvement or benchmark task-success demonstration.

## Administrative and publication safeguards

Proposal approval date and credit compliance require
confirmation from university records.

The preliminary manuscript must not be represented as
published, accepted, or submitted without evidence.

Evaluation-group decisions, signatures, and school approval
are reserved for authorized officials.

No official review or submission completion is claimed.

## Outputs

- reports/midterm/2026-10-01_catchup_evidence_audit.md
- outputs/day16/01_midterm_evidence_audit.json
- outputs/day16/02_midterm_evidence_verification.txt

## Research execution

No new inference, training, or simulator activity occurred
during this evidence-audit block.

The original UESTC Word form remains local and is excluded
from ordinary Git staging.

**Block status:** Independently verified, pending Git checkpoint.
"""

daily = """# Day 16 — October 1 Research Schedule (Catch-up)

**Scheduled date:** October 1, 2026.

**Actual execution date:** October 2, 2026.

**Starting checkpoint:** `60d5c3e`.

## Block 1 — Midterm Evidence Audit

- Identified the original UESTC midterm evaluation form.
- Reviewed its administrative, academic, research, and
  evaluator sections without modifying the Word document.
- Generated a source-grounded research-evidence audit.
- Verified the existing 17-source, 12-source, and 8-source
  provenance manifests.
- Independently recalculated 165 historical comparisons,
  15 control pairs, and four checkpoint measurements.
- Passed 21/21 independent negative/rejection tests.
- Preserved the distinction between experimental findings,
  preliminary manuscripts, and official university approvals.
- Recorded the catch-up execution date accurately.
- Kept the original administrative Word file out of Git.

No new model inference, adapter training, or simulator
execution was performed in Block 1.

**Block 1:** Verified, awaiting Git checkpoint.

**Blocks 2–4:** Not yet completed in this catch-up record.
"""

ledger_section = f"""{LEDGER_HEADING}

**Scheduled:** October 1, 2026.

**Performed:** October 2, 2026.

**Claim:** UESTC midterm preparation has an independently
verified audit of the completed research and its limitations.

**Evidence:**
`reports/midterm/2026-10-01_catchup_evidence_audit.md`

**Machine-readable audit:**
`outputs/day16/01_midterm_evidence_audit.json`

**Independent verification:**
`outputs/day16/02_midterm_evidence_verification.txt`

**Supported scope:** 165 historical first-action comparison
records (15 paired state/seed groups), control-selection
sensitivity, technical frozen-adapter conditioning evidence,
four checkpoint sensitivity measurements, and 21/21
negative/rejection tests.

**Limitations:** No trained-adapter improvement, held-out
generalization, validated synthetic reasoning semantics,
or benchmark task-success improvement established.

**Administrative boundary:** No proposal-approval date,
credit approval, evaluator decision, signature, meeting
completion, or official submission inferred from the
research evidence.

**Original form:** Preserved locally; not committed.
"""

write_new_or_identical(NOTE, note)
write_new_or_identical(DAILY, daily)

original_ledger = git(
    "show", "HEAD:notes/paper1/claim_evidence_ledger.md"
).decode("utf-8")

expected_ledger = (
    original_ledger.rstrip()
    + "\n\n"
    + ledger_section.strip()
    + "\n"
)

if LEDGER.read_text(encoding="utf-8") == original_ledger:
    LEDGER.write_text(
        expected_ledger,
        encoding="utf-8",
    )
    print("Updated claim-evidence ledger")
else:
    require(
        LEDGER.read_text(encoding="utf-8")
        == expected_ledger,
        "Unexpected ledger contents; no overwrite performed",
    )
    print("Claim-evidence ledger already correct")

# Final invariants.
require(
    digest(FORM) == audit["form_sha256"],
    "Word form changed during documentation",
)

for relative, count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
):
    manifest = json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )

    require(
        len(manifest["source_file_sha256"]) == count,
        "Historical evidence manifest changed",
    )

    for source, expected_hash in manifest[
        "source_file_sha256"
    ].items():
        require(
            digest(ROOT / source) == expected_hash,
            "Historical source changed: " + source,
        )

print()
print("PASS: original form unchanged and excluded from Git")
print("PASS: independent evidence review 21/21 recorded")
print("PASS: research note and catch-up daily report")
print("PASS: claim-evidence ledger updated once")
print("PASS: historical source fingerprints preserved")
print("DAY 16 BLOCK 1 DOCUMENTATION: PASS")
