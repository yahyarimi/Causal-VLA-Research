"""
Day 16 Block 2 — Midterm research-section documentation.

Scheduled research date: October 1, 2026.
Actual catch-up work: October 2, 2026.

Updates the Day 16 research records without modifying
the original university form or historical experiments.
"""

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DRAFT = ROOT / (
    "reports/midterm/2026-10-01_catchup_research_sections.md"
)

MANIFEST = ROOT / (
    "outputs/day16/04_midterm_sections_manifest.json"
)

VERIFICATION = ROOT / (
    "outputs/day16/05_midterm_sections_verification.txt"
)

FORM = ROOT / "reports/midterm/Midterm_Report_Draft.docx"

NOTE = ROOT / (
    "notes/day16_block2_midterm_narrative_interpretation.md"
)

DAILY = ROOT / "reports/daily/2026-10-01_catchup.md"
LEDGER = ROOT / "notes/paper1/claim_evidence_ledger.md"

DAILY_HEADING = (
    "## Block 2 — Verified UESTC Midterm Research Narrative"
)

LEDGER_HEADING = (
    "## Day 16 Block 2 — Midterm Research Narrative"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return path.read_text(encoding="utf-8")


def create_once(path, content):
    if path.exists():
        require(
            read(path) == content,
            "Existing document differs: " + str(path),
        )
        print("Already correct:", path.relative_to(ROOT))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print("Created:", path.relative_to(ROOT))


def append_once(path, heading, section):
    relative = str(path.relative_to(ROOT))

    original = git(
        "show", "HEAD:" + relative
    ).decode("utf-8")

    expected = (
        original.rstrip("\n")
        + "\n\n"
        + section.strip()
        + "\n"
    )

    existing = read(path)

    require(
        existing.count(heading) <= 1,
        "Repeated documentation heading: " + relative,
    )

    if existing == original:
        path.write_text(expected, encoding="utf-8")
        print("Updated:", relative)

    else:
        require(
            existing == expected,
            "Unexpected changes to historical record: "
            + relative,
        )
        print("Already recorded:", relative)


print("=" * 72)
print("DAY 16 BLOCK 2 — RESEARCH DOCUMENTATION")
print("=" * 72)

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Expected Git main branch",
)

require(
    git("rev-parse", "--short", "HEAD").decode().strip()
    == "73ccffa",
    "Unexpected Block 1 checkpoint",
)

require(
    git("rev-parse", "--short", "origin/main").decode().strip()
    == "73ccffa",
    "Remote-tracking checkpoint differs",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected staged changes",
)

allowed_changes = {
    "?? experiments/day16/04_generate_midterm_research_sections.py",
    "?? experiments/day16/05_verify_midterm_research_sections.py",
    "?? experiments/day16/06_document_midterm_sections.py",
    "?? outputs/day16/04_midterm_sections_generation.txt",
    "?? outputs/day16/04_midterm_sections_manifest.json",
    "?? outputs/day16/05_midterm_sections_verification.txt",
    "?? outputs/day16/06_midterm_sections_documentation.txt",
    "?? reports/midterm/2026-10-01_catchup_research_sections.md",
    "?? notes/day16_block2_midterm_narrative_interpretation.md",
    " M reports/daily/2026-10-01_catchup.md",
    " M notes/paper1/claim_evidence_ledger.md",
}

actual_changes = {
    entry.decode()
    for entry in git(
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "-z",
    ).split(b"\0")
    if entry
}

require(
    actual_changes <= allowed_changes,
    "Unexpected repository modifications: "
    + repr(sorted(actual_changes - allowed_changes)),
)

manifest = json.loads(read(MANIFEST))
review = read(VERIFICATION)

require(
    manifest["schema_version"]
    == "day16_block2_midterm_sections_v1",
    "Incorrect Block 2 manifest schema",
)

require(
    manifest["starting_commit"] == "73ccffa",
    "Incorrect source checkpoint",
)

require(
    manifest["scheduled_date"] == "2026-10-01"
    and manifest["actual_drafting_date"] == "2026-10-02",
    "Incorrect research chronology",
)

require(
    digest(DRAFT) == manifest["draft_sha256"],
    "Midterm narrative fingerprint mismatch",
)

require(
    digest(FORM) == manifest["original_form_sha256"],
    "Original university form has changed",
)

require(
    len(manifest["source_file_sha256"]) == 6,
    "Expected six research sources",
)

for source, expected in manifest[
    "source_file_sha256"
].items():
    require(
        digest(ROOT / source) == expected,
        "Evidence source changed: " + source,
    )

require(
    "DAY 16 BLOCK 2 INDEPENDENT VERIFICATION: PASS"
    in review,
    "Independent verification missing",
)

require(
    "Deliberate negative tests: 20/20 PASS"
    in review,
    "Negative tests incomplete",
)

require(
    manifest["historical_comparison_rows"] == 165
    and manifest["historical_paired_groups"] == 15
    and manifest["real_checkpoint_first_action_inferences"]
    == 11,
    "Incorrect experimental population",
)

for key in (
    "qualifying_publication_entry_confirmed",
    "official_review_completed",
    "official_submission_completed",
):
    require(
        manifest[key] is False,
        "Unverified administrative claim: " + key,
    )

for key in (
    "additional_model_inferences",
    "additional_training_steps",
    "additional_simulator_actions",
):
    require(
        type(manifest[key]) is int
        and manifest[key] == 0,
        "Unrecorded experimental activity: " + key,
    )

require(
    subprocess.run(
        [
            "git", "check-ignore", "-q",
            "--", "reports/midterm/Midterm_Report_Draft.docx",
        ],
        cwd=ROOT,
    ).returncode == 0,
    "Original Word document is not excluded from Git",
)

# Confirm earlier immutable research manifests.
for relative, count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
):
    record = json.loads(read(ROOT / relative))

    fingerprints = record["source_file_sha256"]

    require(
        len(fingerprints) == count,
        "Historical manifest count mismatch",
    )

    for source, expected in fingerprints.items():
        require(
            digest(ROOT / source) == expected,
            "Historical research evidence changed: " + source,
        )

    print(f"PASS: historical fingerprints {count}/{count}")


note = """# Day 16 Block 2 — UESTC Midterm Narrative Review

**Scheduled research date:** October 1, 2026.

**Actual catch-up execution:** October 2, 2026.

**Starting Git checkpoint:** `73ccffa`.

## Objective

Prepare student-authored thesis research content aligned
with the original UESTC international graduate student
midterm evaluation form.

## Verified deliverable

`reports/midterm/2026-10-01_catchup_research_sections.md`

The working narrative addresses:

1. Research progress of the thesis.
2. Research findings and eligibility safeguards.
3. Incomplete research and technical problems.
4. Proposed methodological solutions and next experiments.

It also separately identifies official fields requiring
university verification or authorized evaluator input.

## Numerical and experimental evidence

The narrative is grounded in 165 historical first-action
comparison records from 15 paired state/seed groups,
rather than 165 independent robotic trials.

Mean historical first-action L2 values are approximately
0.0459959472 for semantic interventions and 0.0418104334
for matched lexical controls.

The expected-state translation comparison changes
from approximately -0.0126433839 with three controls
to +0.0053330208 with two controls after excluding
the potentially meaning-changing 'ready gripping' phrase.

The actual pretrained-checkpoint experiments included
11 first-action inferences and a frozen, untrained
nonzero conditioning probe. They do not demonstrate
improved learned reasoning-action faithfulness.

## Scientific limitations

The structured categorical identifiers have not
been independently validated for semantic correctness.

First-action sensitivity is not equivalent to
closed-loop manipulation task success.

The proposed trainable adapter protocol, held-out
evaluation, and multi-task closed-loop experiments
remain future work.

## Institutional safeguards

The working narrative does not claim a qualifying
published, accepted, or submitted research output.

Research-output authorship and publication status
must be individually verified against UESTC rules.

Proposal approval, earned credits, supervisor comments,
committee votes, signatures, and school approval have
not been inferred or completed.

The original Word form remains unchanged and is
excluded from ordinary Git staging.

## Verification

- Original UESTC form mapping passed.
- Six draft-source fingerprints passed.
- All 165 archived comparison records checked.
- All 15 lexical-control groups checked.
- All four checkpoint measurements checked.
- Twenty deliberate negative/rejection tests passed.

No additional model inference, adapter training,
or simulator execution occurred in this block.

**Status:** Verified working narrative, pending
the Block 2 Git checkpoint.
"""

daily_section = f"""{DAILY_HEADING}

**Actual execution:** October 2, 2026.

- Prepared a separate research narrative aligned with
  the UESTC midterm evaluation form.
- Covered thesis progress, research-output eligibility,
  outstanding technical challenges, and solutions.
- Reused previously verified historical and real-checkpoint
  evidence without running new experiments.
- Verified the six-source narrative provenance record.
- Independently checked 165 historical comparisons,
  15 paired control groups, and four checkpoint measurements.
- Passed 20/20 deliberately invalid narrative tests.
- Preserved the original UESTC administrative Word form.
- Did not represent the working manuscript as a qualifying
  publication or claim official review or submission.

The earlier Block 1 status entry is a historical snapshot
of progress when that block was prepared. Block 1 was
subsequently committed and pushed as `73ccffa`.

**Block 2:** Independently verified, pending Git checkpoint.

**Blocks 3 and 4:** Not yet completed in this catch-up record.
"""

ledger_section = f"""{LEDGER_HEADING}

**Scheduled date:** October 1, 2026.

**Actual research preparation:** October 2, 2026.

**Claim:** A source-grounded student-authored UESTC
midterm research narrative has been drafted and independently
verified, but is not an approved or submitted form.

**Evidence draft:**
`reports/midterm/2026-10-01_catchup_research_sections.md`

**Source manifest:**
`outputs/day16/04_midterm_sections_manifest.json`

**Independent review:**
`outputs/day16/05_midterm_sections_verification.txt`

**Verified scope:** Research-progress descriptions, historical
first-action diagnostics, lexical-control sensitivity,
untrained conditioning-pathway evidence, technical limitations,
and planned training/evaluation methodology.

**Integrity:** Six source fingerprints and 20/20 deliberate
negative tests passed.

**Limitations:** No trained-adapter causal-faithfulness
improvement, held-out generalization, or benchmark
task-success improvement established.

**Publication and administration:** No qualifying publication,
supervisor approval, completed committee evaluation,
or official university submission verified.

**Original university form:** Preserved locally, unchanged,
and excluded from ordinary Git staging.
"""

create_once(NOTE, note)

append_once(
    DAILY,
    DAILY_HEADING,
    daily_section,
)

append_once(
    LEDGER,
    LEDGER_HEADING,
    ledger_section,
)

# Recheck form and immutable sources after documentation.
require(
    digest(FORM) == manifest["original_form_sha256"],
    "Original university form modified during documentation",
)

require(
    digest(DRAFT) == manifest["draft_sha256"],
    "Verified research narrative changed",
)

for source, expected in manifest[
    "source_file_sha256"
].items():
    require(
        digest(ROOT / source) == expected,
        "Evidence changed during documentation: " + source,
    )

print()
print("PASS: six narrative source fingerprints")
print("PASS: original university Word form unchanged")
print("PASS: independent verification 20/20 recorded")
print("PASS: dated research note completed")
print("PASS: catch-up daily report appended once")
print("PASS: claim-evidence ledger appended once")
print("Additional inference/training/simulator actions: 0")
print("DAY 16 BLOCK 2 DOCUMENTATION: PASS")
