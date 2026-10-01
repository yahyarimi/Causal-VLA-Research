"""
Day 16 Block 4: final research closure documentation.

Scheduled research date: 2026-10-01
Actual catch-up work: 2026-10-02

Does not modify original experiments, the verified
closure report, or the original university Word form.
"""

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / (
    "outputs/day16/10_catchup_closure_manifest.json"
)

REPORT = ROOT / (
    "reports/midterm/"
    "2026-10-01_catchup_closure_evidence_review.md"
)

REVIEW = ROOT / (
    "outputs/day16/11_catchup_closure_verification.txt"
)

NOTE = ROOT / (
    "notes/day16_block4_closure_interpretation.md"
)

DAILY = ROOT / "reports/daily/2026-10-01_catchup.md"

LEDGER = ROOT / "notes/paper1/claim_evidence_ledger.md"

DAILY_HEADING = (
    "## Block 4 — Independently Verified Research Closure"
)

LEDGER_HEADING = (
    "## Day 16 Block 4 — Independent Closure Reconciliation"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return path.read_text(encoding="utf-8")


def load(relative):
    return json.loads(read(ROOT / relative))


def create_once(path, content):
    if path.exists():
        require(
            read(path) == content,
            "Existing research document differs: " + str(path),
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

    require(
        heading not in original,
        "Closure section already committed: " + relative,
    )

    expected = (
        original.rstrip("\n")
        + "\n\n"
        + section.strip()
        + "\n"
    )

    current = read(path)

    if current == original:
        path.write_text(expected, encoding="utf-8")
        print("Updated:", relative)

    else:
        require(
            current == expected,
            "Unexpected modifications to " + relative,
        )
        print("Already recorded:", relative)

    require(
        read(path).count(heading) == 1,
        "Duplicate closure documentation heading",
    )


print("=" * 76)
print("DAY 16 BLOCK 4 — FINAL RESEARCH DOCUMENTATION")
print("=" * 76)

# 1. Verify the preceding Git checkpoint.

require(
    git("branch", "--show-current").decode().strip()
    == "main",
    "Expected main branch",
)

require(
    git("rev-parse", "--short", "HEAD").decode().strip()
    == "c573e77",
    "Unexpected Block 3 checkpoint",
)

require(
    git("rev-parse", "--short", "origin/main").decode().strip()
    == "c573e77",
    "Remote checkpoint differs",
)

require(
    git("log", "-3", "--format=%h").decode().splitlines()
    == ["c573e77", "d11b139", "73ccffa"],
    "Previous Block 1–3 commit chain differs",
)

require(
    subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=ROOT,
    ).returncode == 0,
    "Unexpected staged modifications",
)

# 2. Permit only known Block 4 working files.

allowed_changes = {
    "?? experiments/day16/10_generate_catchup_closure.py",
    "?? experiments/day16/11_verify_catchup_closure.py",
    "?? experiments/day16/12_document_catchup_closure.py",
    "?? outputs/day16/10_catchup_closure_generation.txt",
    "?? outputs/day16/10_catchup_closure_manifest.json",
    "?? outputs/day16/11_catchup_closure_verification.txt",
    "?? outputs/day16/12_catchup_closure_documentation.txt",
    "?? reports/midterm/2026-10-01_catchup_closure_evidence_review.md",
    "?? notes/day16_block4_closure_interpretation.md",
    " M reports/daily/2026-10-01_catchup.md",
    " M notes/paper1/claim_evidence_ledger.md",
}

changes = {
    entry.decode()
    for entry in git(
        "status", "--porcelain=v1",
        "--untracked-files=all", "-z"
    ).split(b"\0")
    if entry
}

require(
    changes <= allowed_changes,
    "Unexpected working-tree changes: "
    + repr(sorted(changes - allowed_changes)),
)

# 3. Verify closure evidence.

manifest = json.loads(read(MANIFEST))
verification = read(REVIEW)

require(
    manifest["schema_version"]
    == "day16_block4_closure_review_v1",
    "Incorrect closure manifest schema",
)

require(
    manifest["starting_commit"] == "c573e77",
    "Incorrect closure source checkpoint",
)

require(
    manifest["scheduled_research_date"] == "2026-10-01"
    and manifest["actual_preparation_date"] == "2026-10-02",
    "Incorrect research chronology",
)

require(
    manifest["completed_block_commits"]
    == {
        "block1": "73ccffa",
        "block2": "d11b139",
        "block3": "c573e77",
    },
    "Incorrect prior research checkpoints",
)

require(
    manifest["block4_status"]
    == "prepared_pending_independent_verification",
    "Original review-stage snapshot unexpectedly altered",
)

require(
    manifest["report_path"] == str(REPORT.relative_to(ROOT))
    and sha(REPORT) == manifest["report_sha256"],
    "Reviewed closure report changed",
)

sources = manifest["source_file_sha256"]

require(
    len(sources) == 18,
    "Expected eighteen closure evidence sources",
)

for relative, fingerprint in sources.items():
    require(
        sha(ROOT / relative) == fingerprint,
        "Research evidence changed: " + relative,
    )

require(
    "DAY 16 BLOCK 4 INDEPENDENT VERIFICATION: PASS"
    in verification,
    "Independent Block 4 review missing",
)

require(
    "Independent negative tests: 41/41 PASS"
    in verification,
    "Independent Block 4 negative tests incomplete",
)

require(
    "Previous Block 1–3 negative tests: 70 verified"
    in verification,
    "Prior research-integrity checks incomplete",
)

require(
    manifest["historical_comparison_rows"] == 165
    and manifest["historical_paired_groups"] == 15,
    "Incorrect historical experimental population",
)

require(
    manifest["real_checkpoint_inferences_by_experiment"]
    == {
        "original_baseline": 2,
        "zero_adapter": 3,
        "fixed_probe": 6,
    }
    and manifest["real_checkpoint_inferences_total"] == 11,
    "Incorrect real-checkpoint inference count",
)

require(
    manifest["prior_negative_tests_by_block"]
    == {
        "block1": 21,
        "block2": 20,
        "block3": 29,
    },
    "Incorrect previous negative-test record",
)

require(
    manifest["reasoning_fields"]
    == ["q", "e", "rho", "u", "g"]
    and manifest["gripper_intention_in_u"] is True,
    "Reasoning-state schema changed",
)

require(
    len(manifest["training_readiness_gates"]) == 7
    and all(
        value == "unverified"
        for value in manifest["training_readiness_gates"].values()
    ),
    "Training readiness asserted without evidence",
)

for key in (
    "supervisor_review_confirmed",
    "official_midterm_submission_confirmed",
    "qualifying_publication_confirmed",
    "real_adapter_training_completed",
    "learned_faithfulness_improvement_demonstrated",
    "heldout_generalization_demonstrated",
    "benchmark_task_success_improvement_demonstrated",
):
    require(
        manifest[key] is False,
        "Unsupported scientific or administrative claim: " + key,
    )

for key in (
    "additional_model_inferences",
    "additional_adapter_training_steps",
    "additional_simulator_actions",
):
    require(
        type(manifest[key]) is int
        and manifest[key] == 0,
        "Unverified experimental execution: " + key,
    )

print("PASS: 18/18 closure source fingerprints")
print("PASS: Block 4 independent verification 41/41")
print("PASS: all 70 prior negative tests recorded")
print("PASS: research population and claim boundaries")

# 4. Independently preserve original university Word form.

form_relative = manifest["original_form_path"]
form = ROOT / form_relative

require(
    form.is_file()
    and sha(form) == manifest["original_form_sha256"],
    "Original UESTC Word document changed",
)

require(
    subprocess.run(
        ["git", "check-ignore", "-q", "--", form_relative],
        cwd=ROOT,
    ).returncode == 0,
    "Original Word form no longer excluded from Git",
)

require(
    form_relative.encode()
    not in git("ls-files", "-z").split(b"\0"),
    "Original Word form is tracked",
)

# 5. Revalidate the older provenance chains.

for relative, count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
    ("outputs/day16/04_midterm_sections_manifest.json", 6),
    ("outputs/day16/07_adapter_training_protocol_manifest.json", 13),
):
    older = load(relative)
    fingerprints = older["source_file_sha256"]

    require(
        len(fingerprints) == count,
        "Historical manifest count changed",
    )

    for name, expected in fingerprints.items():
        require(
            sha(ROOT / name) == expected,
            "Historical fingerprint changed: " + name,
        )

    print(f"PASS: older evidence fingerprints {count}/{count}")

# 6. Compose immutable, reproducible documentation.

note = """# Day 16 Block 4 — Independent Research Closure

**Scheduled research date:** October 1, 2026.

**Actual catch-up execution:** October 2, 2026.

**Starting Git checkpoint:** `c573e77`.

## Purpose

Independently reconcile the previous three research
blocks and prepare a reproducible closing research
record without running new model experiments.

## Research evidence reconciliation

The archived historical intervention study contains
165 first-action comparisons organized into 15 paired
state/seed groups.

Those records are not 165 independent robotic tasks.

The control-selection sensitivity has been reproduced
from the archived action-difference vectors. Removing
a potentially meaning-changing lexical control alters
the observed expected-state translation contrast.

The archived real pretrained-checkpoint evidence
contains two baseline, three zero-adapter, and six
fixed-probe first-action inferences.

The eleven inferences belong to three separate
experiments. The fixed probe is untrained.

Zero-adapter preservation, model restoration,
probe repeatability, and four numerical sensitivity
measurements were independently checked.

## Verification

- Eighteen closure source fingerprints verified.
- Historical 165 comparisons checked.
- Fifteen paired groups checked.
- Eleven archived checkpoint inferences reconciled.
- Forty-one Block 4 deliberate negative tests passed.
- Seventy earlier negative tests confirmed by logs.
- Historical source manifests remained consistent.

In total, 111 negative tests are recorded across
Blocks 1–4. These are research-integrity checks,
not robotic trials or evidence of task success.

## Research limitations

The five-field representation is preserved:
`(q, e, rho, u, g)`.

Gripper intention belongs within `u`.

The semantic correctness of the synthetic fixed-probe
categorical inputs remains unvalidated.

All seven training-readiness gates remain unverified.

Real pretrained-policy adapter training has not yet
been completed. No improvement in learned causal
faithfulness, held-out generalization, or benchmark
task success has been established by this catch-up.

## Administrative limitations

The original UESTC Word form is unchanged and
excluded from ordinary Git staging.

The student-authored research narrative is not
a signed or submitted university evaluation.

No supervisor evaluation, qualifying publication,
committee approval, or official submission is
asserted by these records.

## Next technical priorities

Establish precise reviewed definitions for the five
reasoning fields, including time-valid labels.

Locate or prepare reviewable expert-demonstration
annotations and trajectory-grouped dataset splits.

Inspect the actual pretrained policy's native
training objective and prove gradient flow to the
adapter while preserving backbone weights.

Only after the corresponding gates have been verified
should bounded real-adapter training be considered.

## Research execution scope

New pretrained-model inferences: 0.

New adapter-training steps: 0.

New simulator actions: 0.

**Block 4 evidence status:** Independently verified,
awaiting final Git commit and push.
"""

daily_section = f"""{DAILY_HEADING}

**Actual execution:** October 2, 2026.

- Reconciled all three preceding committed Day 16
  research checkpoints.
- Independently verified 165 historical first-action
  comparisons grouped into 15 paired state/seed groups.
- Recomputed expected-state lexical-control contrasts
  and confirmed their sensitivity to control selection.
- Reconciled two original-baseline, three zero-adapter,
  and six fixed-probe historical inferences.
- Verified the original UESTC Word form remains
  unchanged and excluded from Git.
- Rechecked 18 closure evidence sources and all
  applicable earlier provenance manifests.
- Completed 41/41 independent Block 4 negative tests;
  confirmed 70 earlier negative tests by their logs.
- Preserved all seven training-readiness gates
  as unverified.
- Performed no new model inference, adapter training,
  or simulator execution.

**Scientific conclusion:** The research has a
verified diagnostic and integration foundation,
but no demonstrated trained-adapter improvement
in causal faithfulness, generalization, or
closed-loop robotic task success.

**Administrative conclusion:** Student research
materials have not been confirmed as officially
reviewed, signed, or submitted.

**Block 4:** Independently verified, pending
final Git commit and push.

**Day 16:** Four blocks prepared and independently
verified; final repository closure still pending.
"""

ledger_section = f"""{LEDGER_HEADING}

**Scheduled research date:** October 1, 2026.

**Actual catch-up execution:** October 2, 2026.

**Claim:** The October 1 catch-up's four research
blocks have been reconciled through a source-grounded
closure audit and an independent review.

**Closure report:**
`reports/midterm/2026-10-01_catchup_closure_evidence_review.md`

**Closure provenance:**
`outputs/day16/10_catchup_closure_manifest.json`

**Independent review:**
`outputs/day16/11_catchup_closure_verification.txt`

**Verified historical evidence:** 165 first-action
comparison records in 15 paired groups; eleven
archived model inferences across baseline (2),
zero-adapter (3), and untrained fixed-probe (6)
experiments.

**Integrity checks:** Eighteen closure-source
fingerprints and 41/41 Block 4 negative tests
passed, with 70 previous tests confirmed.

**Interpretation boundary:** First-action sensitivity
is not proof of learned causal faithfulness or
successful robotic task execution.

**Training status:** Seven readiness gates remain
unverified; no new training or simulator execution.

**Administrative boundary:** No publication,
supervisor review, university approval, or official
midterm submission has been verified.

**Chronology:** Scheduled October 1 work was
prepared and reviewed October 2.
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

# 7. Ensure research sources stayed unchanged.

require(
    sha(REPORT) == manifest["report_sha256"],
    "Closure report changed during documentation",
)

require(
    sha(form) == manifest["original_form_sha256"],
    "Original university form changed during documentation",
)

for relative, fingerprint in sources.items():
    require(
        sha(ROOT / relative) == fingerprint,
        "Evidence changed during documentation: " + relative,
    )

require(
    read(DAILY).count(DAILY_HEADING) == 1
    and read(LEDGER).count(LEDGER_HEADING) == 1,
    "Duplicate final closure documentation",
)

print()
print("PASS: final research interpretation created")
print("PASS: Day 16 daily report appended once")
print("PASS: claim-evidence ledger appended once")
print("PASS: all 18 closure source hashes unchanged")
print("PASS: original UESTC Word form unchanged")
print("PASS: correct research chronology")
print("PASS: no new inference, training, or simulation")
print("DAY 16 BLOCK 4 DOCUMENTATION: PASS")
