"""
September 30 — Block 4 research documentation.

Append a dated midterm addendum, close the daily research record,
and document the independently reviewed integrated manuscript.

The September 29 midterm snapshot body and all earlier manuscript
and experiment files remain unchanged.
"""

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

INTEGRATED = ROOT / (
    "papers/paper1/"
    "integrated_preliminary_manuscript_2026-09-30.md"
)

MANIFEST = ROOT / "outputs/day15/10_consolidation_manifest.json"
REVIEW = ROOT / "outputs/day15/11_integrated_manuscript_review.txt"

INITIAL_FAILURE = (
    ROOT / "outputs/day15/"
    "10_consolidation_generation_initial_failure.txt"
)

NOTE = ROOT / "notes/day15_block4_consolidation_review.md"
DAILY = ROOT / "reports/daily/2026-09-30.md"
LEDGER = ROOT / "notes/paper1/claim_evidence_ledger.md"

MIDTERM = ROOT / "reports/midterm/2026-10-01_evidence_snapshot.md"

DAILY_HEADING = (
    "## Block 4 — Manuscript Consolidation and Independent Review"
)

LEDGER_HEADING = (
    "## September 30 — Integrated Preliminary Manuscript"
)

MIDTERM_HEADING = (
    "## September 30 Addendum — Verified Manuscript Preparation"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_at_head(relative):
    return subprocess.check_output(
        ["git", "show", "HEAD:" + relative],
        cwd=ROOT,
        text=True,
    )


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def create_note(path, content):
    if path.exists():
        require(
            path.read_text(encoding="utf-8") == content,
            "An existing Block 4 note differs",
        )
        print("Already correct:", path.relative_to(ROOT))
    else:
        write_atomic(path, content)
        print("Created:", path.relative_to(ROOT))


def append_once(path, heading, section):
    relative = str(path.relative_to(ROOT))
    original = original_at_head(relative)
    existing = path.read_text(encoding="utf-8")

    expected_updated = (
        original.rstrip() + "\n\n" + section.strip() + "\n"
    )

    require(
        existing.count(heading) <= 1,
        "Duplicate documentation heading: " + relative,
    )

    if heading in existing:
        require(
            existing == expected_updated,
            "Existing appended section differs from expected content: "
            + relative,
        )
        print("Already recorded:", relative)
        return

    require(
        existing == original,
        "Unexpected pre-existing changes to " + relative,
    )

    write_atomic(path, expected_updated)
    print("Updated:", relative)


def check_fingerprints(manifest, expected_count):
    sources = manifest["source_file_sha256"]

    require(
        len(sources) == expected_count,
        "Unexpected fingerprint-source count",
    )

    for relative, expected in sources.items():
        require(
            sha256(ROOT / relative) == expected,
            "Research source changed: " + relative,
        )


review = REVIEW.read_text(encoding="utf-8")

for marker in (
    "Consolidation source fingerprints: 8/8 PASS",
    "Earlier source manifests: 17/17 and 12/12 PASS",
    "Embedded verified manuscript sections: 2/2 PASS",
    "Historical action comparisons: 165/165 PASS",
    "Lexical-control pairs: 15/15 PASS",
    "Real-checkpoint action measurements: 4/4 PASS",
    "Independent cross-section negative tests: 14/14 PASS",
    "SEPTEMBER 30 BLOCK 4 INDEPENDENT REVIEW: PASS",
):
    require(
        marker in review,
        "Incomplete independent review record: " + marker,
    )

require(
    INITIAL_FAILURE.is_file()
    and "Starting working tree is not clean"
    in INITIAL_FAILURE.read_text(encoding="utf-8"),
    "Initial consolidation bootstrap failure was not preserved",
)

manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

method_manifest = json.loads(
    (
        ROOT / "outputs/day15/04_methodology_source_manifest.json"
    ).read_text(encoding="utf-8")
)

results_manifest = json.loads(
    (
        ROOT / "outputs/day15/07_results_source_manifest.json"
    ).read_text(encoding="utf-8")
)

check_fingerprints(manifest, 8)
check_fingerprints(method_manifest, 17)
check_fingerprints(results_manifest, 12)

require(
    sha256(INTEGRATED)
    == manifest["integrated_manuscript_sha256"],
    "Integrated manuscript fingerprint mismatch",
)

require(
    manifest["starting_commit"] == "0500841",
    "Unexpected starting research checkpoint",
)

require(
    manifest["additional_model_inferences"] == 0
    and manifest["additional_adapter_training_steps"] == 0
    and manifest["additional_simulator_actions"] == 0,
    "Unexpected Block 4 experimental execution",
)

# None of the living documents being updated should be frozen
# sources in the Block 2, 3, or 4 source manifests.
living = {
    str(p.relative_to(ROOT))
    for p in (NOTE, DAILY, LEDGER, MIDTERM)
}

for previous in (method_manifest, results_manifest, manifest):
    require(
        not living.intersection(previous["source_file_sha256"]),
        "Documentation would invalidate an existing source manifest",
    )

midterm_original = original_at_head(
    "reports/midterm/2026-10-01_evidence_snapshot.md"
)

require(
    midterm_original.startswith(
        "# October 1 Midterm — Evidence Snapshot"
    ),
    "Unexpected original midterm snapshot",
)

require(
    "**Prepared:** September 29, 2026."
    in midterm_original,
    "Original September 29 provenance is missing",
)

note = """# Day 15 — Block 4: Manuscript Consolidation and Review

Date: September 30, 2026

## Objective

Integrate the independently verified Paper 1 methodology
and preliminary results into one working manuscript, conduct
cross-section review, update the supervisor-facing midterm
preparation record, and prepare the final daily Git checkpoint.

## Integrated manuscript

The integrated preliminary manuscript contains an abstract,
introduction, distinct experimental pathways, complete verified
methodology and results sections, integrated interpretation,
outstanding work, and reproducibility references.

The original methodology and results bodies are embedded in
full with heading-level adjustments only.

The original source drafts have not been edited.

## Evidence and independent review

- Eight consolidation-source fingerprints passed.
- Earlier 17-source and 12-source manifests passed.
- Both verified manuscript bodies passed exact-content checks.
- All 165 historical first-action comparisons were checked.
- All 15 lexical-control pairs were checked.
- Four real-checkpoint action measurements were checked.
- Fourteen in-memory negative/rejection tests passed.

The initial consolidation failure was caused by the generator
mistakenly rejecting its own untracked bootstrap files.
That failure log was preserved and the bootstrap check corrected.

## Scientific conclusions and boundaries

The historical prompt diagnostic shows action sensitivity.
Its semantic-versus-lexical ordering varies across noise seeds.

The expected-state comparison reverses when the potentially
meaning-changing phrase 'ready gripping' is excluded.

Real-checkpoint zero-adapter identity and frozen, untrained
categorical-probe sensitivity establish technical conditioning
pathway feasibility under the tested conditions.

Historical prompt experiments, the separate real-checkpoint
adapter tests, and earlier short-horizon simulator actions
remain distinct evidence categories.

The adapter has not been trained on demonstrations.
No independently validated synthetic-ID semantics, learned
causal reasoning-action faithfulness improvement, held-out
generalization, or benchmark task success is claimed.

## Midterm preparation

A September 30 addendum was prepared for the existing
October 1 supervisor-facing evidence snapshot.

Its original September 29 preparation record remains intact.
No claim is made that the October 1 review or official form
submission has already occurred.

## Evidence pointers

- papers/paper1/integrated_preliminary_manuscript_2026-09-30.md
- outputs/day15/10_consolidation_manifest.json
- outputs/day15/11_integrated_manuscript_review.txt
- reports/midterm/2026-10-01_evidence_snapshot.md

## Final requirement

Complete the post-documentation verification and create/push
the clean Block 4 Git checkpoint before closing Day 15.
"""

daily_section = f"""{DAILY_HEADING}

- Generated the integrated preliminary Paper 1 manuscript
  from the independently verified methodology and results drafts.
- Preserved their complete scientific content and numerical tables.
- Verified eight consolidation-source fingerprints and both
  earlier evidence manifests (17/17 and 12/12).
- Independently reviewed 165 historical comparisons,
  15 lexical-control pairs, and four real-checkpoint measurements.
- Passed all 14 cross-section negative/rejection tests.
- Preserved and corrected the initial generator bootstrap-check
  failure without modifying historical research evidence.
- Added a September 30 preparation update to the existing
  October 1 supervisor-facing midterm evidence snapshot.
- Preserved the earlier snapshot's September 29 statements;
  the October 1 review and official submission are not
  represented as already completed.
- No additional model inference, adapter training, or
  simulator execution.
- Final post-documentation verification and Git checkpoint
  are required to close Day 15.
"""

ledger_section = f"""{LEDGER_HEADING}

**Status:** Independently reviewed integrated preliminary
manuscript, not a submitted publication or demonstrated
trained-adapter performance improvement.

Integrated document:
`papers/paper1/integrated_preliminary_manuscript_2026-09-30.md`

Evidence and provenance:
`outputs/day15/10_consolidation_manifest.json`

Independent cross-section review:
`outputs/day15/11_integrated_manuscript_review.txt`

Both previously verified manuscript sections were embedded
completely. The consolidation review passed eight source-file
fingerprints, the earlier 17-source and 12-source manifests,
165 historical comparisons, 15 lexical-control pairs, four
real-checkpoint action measurements, and 14 negative tests.

The historical task-text diagnostics and original-instruction
adapter tests remain distinct. Previous short-horizon simulator
evidence is reported separately.

A trained reasoning-conditioned policy has not yet been
demonstrated to improve causal faithfulness, generalization,
or full-task benchmark performance.

The October 1 midterm snapshot has a dated September 30
preparation addendum; no review or submission outcome
is asserted.
"""

midterm_section = f"""{MIDTERM_HEADING}

**Update prepared:** September 30, 2026, before the planned
October 1 review.

This is an addendum to the original September 29 preparation
snapshot. Statements above retain their September 29 date
context; this addendum records subsequent research progress.

### Newly completed manuscript preparation

An integrated preliminary Paper 1 manuscript has been prepared:

`papers/paper1/integrated_preliminary_manuscript_2026-09-30.md`

It includes the research objective, five-field representation,
historical diagnostic protocol, separate adapter-integration
methodology, verified preliminary results, discussion,
limitations, and next-stage requirements.

The methodology and results were first independently verified
as separate drafts and then embedded completely in the
integrated manuscript.

### Updated evidence status

| Evidence item | September 30 status |
|---|---|
| Historical prompt comparisons | 165 verified rows from 15 paired state/seed groups |
| Control-selection sensitivity | Verified descriptive reversal after excluding 'ready gripping' |
| Original-instruction baseline and zero adapter | Exact first-action identity established for the tested checkpoint configuration |
| Fixed untrained categorical probe | Four independently recomputed first-action sensitivity measurements |
| Integrated manuscript source integrity | Eight consolidation fingerprints and prior 17-source and 12-source manifests passed |
| Cross-section independent review | 14/14 negative/rejection tests passed |
| Additional inference, adapter training, or simulator execution on September 30 | None |

The earlier 25 simulator actions remain separate short-horizon
feasibility evidence and are not a benchmark success-rate result.

### Interpretation for supervisor review

The current evidence supports a functioning VLA evaluation
environment, controlled prompt-based action diagnostics,
and technical feasibility of separately supplied conditioning.

It does not yet demonstrate improved learned
reasoning–action faithfulness, independently validated
synthetic reasoning-ID semantics, held-out generalization,
or improved closed-loop task success.

Outstanding work includes semantic annotation review,
prespecified adapter training and parameter-freezing
protocols, held-out comparisons, and separate simulator
evaluation.

**Review status:** This is preparation material. The October 1
review and any official submission are not recorded as
completed in this addendum.
"""

create_note(NOTE, note)

append_once(DAILY, DAILY_HEADING, daily_section)
append_once(LEDGER, LEDGER_HEADING, ledger_section)
append_once(MIDTERM, MIDTERM_HEADING, midterm_section)

check_fingerprints(manifest, 8)
check_fingerprints(method_manifest, 17)
check_fingerprints(results_manifest, 12)

require(
    sha256(INTEGRATED)
    == manifest["integrated_manuscript_sha256"],
    "Integrated manuscript changed after documentation",
)

print()
print("Consolidation fingerprints: 8/8 PASS")
print("Previous source manifests: 17/17 and 12/12 PASS")
print("Integrated manuscript fingerprint: PASS")
print("Original September 29 midterm text: PRESERVED")
print("Independent cross-section negative tests: 14/14 recorded")
print("Additional inference/training/simulator actions: 0")
print("SEPTEMBER 30 BLOCK 4 DOCUMENTATION: PASS")
