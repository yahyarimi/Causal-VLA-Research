"""
Day 16, Block 1 — UESTC midterm evidence audit.

Scheduled research date: October 1, 2026.
Catch-up preparation date: October 2, 2026.

Read-only review of the original Word form and frozen
September 30 research evidence.

Does not edit the Word document, run model inference,
train an adapter, or execute simulator actions.
"""

import hashlib
import json
import math
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

FORM = ROOT / "reports/midterm/Midterm_Report_Draft.docx"

REPORT = ROOT / (
    "reports/midterm/"
    "2026-10-01_catchup_evidence_audit.md"
)

DATA = ROOT / "outputs/day16/01_midterm_evidence_audit.json"

SOURCES = [
    "papers/paper1/integrated_preliminary_manuscript_2026-09-30.md",
    "reports/midterm/2026-10-01_evidence_snapshot.md",
    "notes/day12_midterm_evidence_package.md",
    "outputs/day15/07_results_recomputed_metrics.json",
    "outputs/day15/10_consolidation_manifest.json",
    "outputs/day15/11_integrated_manuscript_review.txt",
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def approximately(actual, expected, label):
    require(
        math.isclose(
            float(actual),
            float(expected),
            abs_tol=1e-9,
            rel_tol=0.0,
        ),
        "Evidence mismatch: " + label,
    )


def verify_existing_manifest(relative, expected_count):
    record = read_json(relative)
    sources = record["source_file_sha256"]

    require(
        len(sources) == expected_count,
        "Unexpected source-manifest count: " + relative,
    )

    for source, expected in sources.items():
        require(
            digest(ROOT / source) == expected,
            "Changed historical research source: " + source,
        )


def save_new(path, content):
    require(
        not path.exists(),
        "Refusing to overwrite existing artifact: " + str(path),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


print("=" * 72)
print("DAY 16 — BLOCK 1: MIDTERM EVIDENCE AUDIT")
print("=" * 72)

# -------------------------------------------------------
# 1. Verify starting checkpoint and existing evidence.
# -------------------------------------------------------

branch = subprocess.check_output(
    ["git", "branch", "--show-current"],
    cwd=ROOT,
    text=True,
).strip()

head = subprocess.check_output(
    ["git", "rev-parse", "--short", "HEAD"],
    cwd=ROOT,
    text=True,
).strip()

require(branch == "main", "Expected main branch")
require(head == "60d5c3e", "Unexpected starting commit")

for name in SOURCES:
    require((ROOT / name).is_file(), "Missing source: " + name)

verify_existing_manifest(
    "outputs/day15/04_methodology_source_manifest.json",
    17,
)

verify_existing_manifest(
    "outputs/day15/07_results_source_manifest.json",
    12,
)

verify_existing_manifest(
    "outputs/day15/10_consolidation_manifest.json",
    8,
)

review = (
    ROOT / "outputs/day15/11_integrated_manuscript_review.txt"
).read_text(encoding="utf-8")

require(
    "SEPTEMBER 30 BLOCK 4 INDEPENDENT REVIEW: PASS"
    in review,
    "Integrated manuscript lacks verified review",
)

consolidation = read_json(
    "outputs/day15/10_consolidation_manifest.json"
)

require(
    digest(
        ROOT / consolidation["integrated_manuscript_path"]
    ) == consolidation["integrated_manuscript_sha256"],
    "Integrated manuscript changed",
)

# -------------------------------------------------------
# 2. Examine the entire original midterm Word form.
# -------------------------------------------------------

require(FORM.is_file(), "Original Word form not found")
require(zipfile.is_zipfile(FORM), "Invalid Word container")

form_hash_before = digest(FORM)

namespace = {
    "w": (
        "http://schemas.openxmlformats.org/"
        "wordprocessingml/2006/main"
    )
}

with zipfile.ZipFile(FORM) as archive:
    require(
        "word/document.xml" in archive.namelist(),
        "Main Word document XML missing",
    )
    document = ET.fromstring(
        archive.read("word/document.xml")
    )

paragraphs = []

for paragraph in document.findall(
    ".//w:body//w:p", namespace
):
    content = "".join(
        node.text or ""
        for node in paragraph.findall(".//w:t", namespace)
    ).strip()

    if content:
        paragraphs.append(content)

complete_text = "\n".join(paragraphs)

required_labels = {
    "Institution and degree": (
        "Thesis Mid-term Evaluation Form",
    ),
    "Proposal approval": (
        "The Time of Thesis Proposal Approved",
    ),
    "Credit requirements": (
        "Has it reached the credit requirement",
    ),
    "Research progress": (
        "Research Progress of Thesis",
    ),
    "Research findings": (
        "Research Findings at Certain Stages",
    ),
    "Problems and solutions": (
        "Major Problems and Solutions",
    ),
    "Evaluation group": (
        "Signature of Evaluation Group",
    ),
    "School approval": (
        "Approval of the School",
    ),
}

detected = {}

for label, phrase in required_labels.items():
    expected_phrases = (
        (phrase,)
        if isinstance(phrase, str)
        else tuple(phrase)
    )

    require(
        bool(expected_phrases)
        and all(
            isinstance(item, str) and bool(item)
            for item in expected_phrases
        ),
        "Invalid form-label specification: " + label,
    )

    found = all(
        item.casefold() in complete_text.casefold()
        for item in expected_phrases
    )
    detected[label] = found

    require(
        found,
        "Expected UESTC form section not found: " + label,
    )

require(
    len(paragraphs) >= 40,
    "Unexpectedly incomplete Word text extraction",
)

require(
    digest(FORM) == form_hash_before,
    "Original Word form was modified",
)

# -------------------------------------------------------
# 3. Check numerical claims against verified results.
# -------------------------------------------------------

metrics = read_json(
    "outputs/day15/07_results_recomputed_metrics.json"
)

historical = metrics["historical"]
control = historical["control_sensitivity"]
real = metrics["real_checkpoint"]

require(
    (
        historical["state_count"],
        historical["seed_count"],
        historical["paired_groups"],
        historical["comparison_rows"],
    ) == (5, 3, 15, 165),
    "Historical protocol count mismatch",
)

approximately(
    historical["overall"]["semantic_mean"],
    0.04599594718759523,
    "Historical semantic mean",
)

approximately(
    historical["overall"]["matched_surface_mean"],
    0.041810433392742305,
    "Historical lexical-control mean",
)

approximately(
    control["three_controls"]["mean"],
    -0.012643383927817954,
    "Three-control comparison",
)

approximately(
    control["filtered_two_controls"]["mean"],
    0.0053330208294755915,
    "Filtered-control comparison",
)

require(
    control["three_controls"]["positive_count"] == 0
    and control["three_controls"]["negative_count"] == 15,
    "Incorrect three-control pair signs",
)

require(
    control["filtered_two_controls"]["positive_count"] == 14
    and control["filtered_two_controls"]["negative_count"] == 1,
    "Incorrect filtered-control pair signs",
)

require(
    real["first_action_inferences"] == 11
    and real["probe_trained"] is False
    and real["semantic_validity_established"] is False
    and real["adapter_training_steps"] == 0
    and real["simulator_actions"] == 0,
    "Incorrect trained-adapter or experimental scope",
)

expected_checkpoint = {
    "normalized_probe_activation_l2": 0.5344548462125691,
    "normalized_reasoning_id_change_l2": 0.5423389970838115,
    "postprocessed_probe_activation_l2": 0.14636621476912923,
    "postprocessed_reasoning_id_change_l2": 0.1615839140400819,
}

for key, value in expected_checkpoint.items():
    approximately(
        real["measurements"][key],
        value,
        "Real-checkpoint metric: " + key,
    )

# -------------------------------------------------------
# 4. Verify the original midterm record's provenance.
# -------------------------------------------------------

snapshot = (
    ROOT / "reports/midterm/2026-10-01_evidence_snapshot.md"
).read_text(encoding="utf-8")

require(
    "**Prepared:** September 29, 2026."
    in snapshot,
    "Original midterm snapshot provenance missing",
)

require(
    "## September 30 Addendum"
    in snapshot,
    "Verified September 30 update is missing",
)

# -------------------------------------------------------
# 5. Produce a conservative, form-aligned audit.
# -------------------------------------------------------

audit = {
    "schema_version": "day16_midterm_evidence_audit_v1",
    "scheduled_research_date": "2026-10-01",
    "catchup_preparation_date": "2026-10-02",
    "starting_commit": head,
    "form_path": str(FORM.relative_to(ROOT)),
    "form_sha256": form_hash_before,
    "form_nonempty_paragraph_count": len(paragraphs),
    "detected_form_sections": detected,
    "source_file_sha256": {
        source: digest(ROOT / source)
        for source in SOURCES
    },
    "historical_state_count": 5,
    "historical_seed_count": 3,
    "historical_paired_group_count": 15,
    "historical_comparison_rows": 165,
    "historical_semantic_mean": historical[
        "overall"
    ]["semantic_mean"],
    "historical_surface_mean": historical[
        "overall"
    ]["matched_surface_mean"],
    "three_control_contrast": control[
        "three_controls"
    ]["mean"],
    "filtered_two_control_contrast": control[
        "filtered_two_controls"
    ]["mean"],
    "real_checkpoint_first_action_inferences": 11,
    "real_checkpoint_measurements": real["measurements"],
    "trained_adapter_demonstrated": False,
    "trained_adapter_improvement_demonstrated": False,
    "heldout_generalization_demonstrated": False,
    "full_benchmark_success_demonstrated": False,
    "review_completed_by_this_audit": False,
    "official_form_submitted_by_this_audit": False,
    "additional_model_inferences": 0,
    "additional_training_steps": 0,
    "additional_simulator_actions": 0,
}

report = f"""# UESTC MSc Midterm — Evidence and Form-Readiness Audit

**Scheduled research day:** October 1, 2026.

**Catch-up audit prepared:** October 2, 2026.

**Research checkpoint:** `{head}`.

**Status:** Research-document preparation only.
No claim is made that the university's official midterm evaluation
or submission has been completed.

## 1. Source and form identification

Original user-provided Word form:
`reports/midterm/Midterm_Report_Draft.docx`

The extracted title identifies it as the UESTC Thesis Mid-term
Evaluation Form for International Graduate Students.

It includes university administrative, research-progress,
research-findings, problem-solving, and evaluator sections.

The original document remains unchanged. The audit does not
automatically establish whether every form field has been
completed, particularly where table cells or checkboxes
require visual confirmation.

## 2. Independently supported thesis progress

The research concerns improving causal reasoning–action
faithfulness in Vision–Language–Action models for robotic
manipulation.

Completed research engineering includes a pretrained SmolVLA
inference/evaluation pathway and historical short-horizon
LIBERO simulator feasibility experiments.

An integrated preliminary Paper 1 manuscript was prepared
and independently reviewed by September 30.

The historical prompt-based diagnostic comprises five archived
initial states, three sampling-noise seeds, fifteen paired
state/seed groups, and 165 first-action comparison records.

The combined semantic-intervention mean first-action L2 is
{historical['overall']['semantic_mean']:.10f}.

The same-length lexical-control mean is
{historical['overall']['matched_surface_mean']:.10f}.

Their descriptive ordering varies across the recorded noise
seeds.

The expected-state contrast is
{control['three_controls']['mean']:+.10f} using three controls
and {control['filtered_two_controls']['mean']:+.10f} after
excluding the potentially meaning-changing phrase
'ready gripping'.

These are descriptive repeated measurements, not 165
independent robotic trials or evidence of improved
causal reasoning–action faithfulness.

## 3. Separately verified adapter development

A separately supplied five-field conditioning-adapter interface
has been integrated into the actual pretrained checkpoint.

The zero adapter preserves the tested original first-action
prediction.

The deterministic fixed nonzero probe is untrained and uses
synthetic categorical IDs without independent semantic
validation.

The normalized first-action L2 values are:

- Adapter activation: {real['measurements']['normalized_probe_activation_l2']:.12f}.
- Single categorical-ID change: {real['measurements']['normalized_reasoning_id_change_l2']:.12f}.

The corresponding postprocessed values are:

- Adapter activation: {real['measurements']['postprocessed_probe_activation_l2']:.12f}.
- Single categorical-ID change: {real['measurements']['postprocessed_reasoning_id_change_l2']:.12f}.

The September 29 real-checkpoint investigation recorded
eleven first-action inferences and no adapter training or
simulator actions within those experiments.

Earlier short-horizon simulator actions are separate feasibility
evidence and are not a full benchmark success-rate result.

## 4. Major unresolved scientific problems

- Establish independently reviewed meanings for the structured
  reasoning fields and categorical identifiers.
- Specify the supervised adapter-training objective and the
  exact frozen-backbone/parameter-update contract.
- Define leakage-safe training, validation, and testing splits.
- Develop semantically reviewed controls and coherent,
  instruction-consistent interventions.
- Validate physical action direction and gripper-command
  semantics rather than interpreting action L2 alone.
- Conduct held-out evaluation and separate closed-loop
  multi-task robot testing.

No trained-adapter performance improvement, independent
semantic correctness, held-out generalization, or benchmark
task-success improvement has been demonstrated.

## 5. Official midterm-form information requiring confirmation

The research evidence alone does not establish the official
thesis-proposal approval date, earned-credit compliance,
student-identification fields, or the form's required
institutional approvals.

Publication or research-output entries must be verified
individually against the form's authorship and status rules.
A preliminary manuscript is not automatically a published,
accepted, or submitted research output.

Evaluation-group opinions, voting decisions, signatures,
and school approval belong to authorized evaluators and
must not be fabricated or pre-completed.

## 6. Preparation status and next steps

**Ready for source-grounded drafting:** Research progress,
preliminary findings, scientific problems, limitations, and
proposed next experiments.

**Requires separate confirmation:** Administrative fields,
proposal approval and credit status, qualifying research
outputs, and any official review/submission status.

**Next action:** Independently verify this audit, then prepare
the form-aligned research narrative while preserving the
original Word document and review sections.

The October 1 catch-up preparation is being performed on
October 2 and is not backdated to imply earlier execution.

## 7. Evidence provenance

Integrated preliminary manuscript:
`papers/paper1/integrated_preliminary_manuscript_2026-09-30.md`

Supervisor-facing historical evidence snapshot:
`reports/midterm/2026-10-01_evidence_snapshot.md`

Machine-readable numerical results:
`outputs/day15/07_results_recomputed_metrics.json`

September 30 cross-section review:
`outputs/day15/11_integrated_manuscript_review.txt`

This audit's machine-readable evidence record:
`outputs/day16/01_midterm_evidence_audit.json`
"""

require(
    digest(FORM) == form_hash_before,
    "The original Word form changed during the audit",
)

save_new(REPORT, report)
save_new(DATA, json.dumps(audit, indent=2) + "\n")

print("PASS: checkpoint and historical source manifests")
print("PASS: original Word form inspected without modification")
print("Word form nonempty paragraphs:", len(paragraphs))
print("Verified form sections:", len(detected))
print("PASS: historical comparison scope and control sensitivity")
print("PASS: all four archived real-checkpoint measurements")
print("PASS: dated supervisor-facing evidence provenance")
print("New pretrained inference/training/simulator actions: 0")
print("Audit report:", REPORT.relative_to(ROOT))
print("Machine-readable audit:", DATA.relative_to(ROOT))
print("DAY 16 BLOCK 1 MIDTERM EVIDENCE GENERATION: PASS")
