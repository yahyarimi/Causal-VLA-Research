"""
Day 16, Block 2 — UESTC midterm research-section draft.

Scheduled day: October 1, 2026.
Actual catch-up preparation: October 2, 2026.

Produces a separate, evidence-grounded Markdown working
draft and source-fingerprint manifest.

Does not alter the original university Word form.
Does not perform inference, training, or simulation.
"""

import hashlib
import json
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

FORM = ROOT / "reports/midterm/Midterm_Report_Draft.docx"

AUDIT = ROOT / "outputs/day16/01_midterm_evidence_audit.json"

REPORT = ROOT / (
    "reports/midterm/"
    "2026-10-01_catchup_research_sections.md"
)

MANIFEST = ROOT / (
    "outputs/day16/04_midterm_sections_manifest.json"
)

SOURCES = (
    "reports/midterm/Midterm_Report_Draft.docx",
    "outputs/day16/01_midterm_evidence_audit.json",
    "reports/midterm/2026-10-01_catchup_evidence_audit.md",
    "outputs/day16/02_midterm_evidence_verification.txt",
    "papers/paper1/integrated_preliminary_manuscript_2026-09-30.md",
    "outputs/day15/07_results_recomputed_metrics.json",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def save_new_or_identical(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        require(
            path.read_text(encoding="utf-8") == content,
            "Existing artifact differs: " + str(path),
        )
        print("Existing output verified:", path.relative_to(ROOT))
    else:
        path.write_text(content, encoding="utf-8")
        print("Created:", path.relative_to(ROOT))


print("=" * 74)
print("DAY 16 — BLOCK 2: UESTC MIDTERM RESEARCH NARRATIVE")
print("=" * 74)

# 1. Verify repository checkpoint.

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

remote = subprocess.check_output(
    ["git", "rev-parse", "--short", "origin/main"],
    cwd=ROOT,
    text=True,
).strip()

require(branch == "main", "Incorrect Git branch")
require(head == "73ccffa", "Incorrect Block 1 checkpoint")
require(remote == head, "Remote-tracking checkpoint differs")

# 2. Recheck historical manifests.

for relative, count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
):
    record = load(relative)
    hashes = record["source_file_sha256"]

    require(
        len(hashes) == count,
        "Incorrect historical manifest count",
    )

    for name, expected in hashes.items():
        require(
            digest(ROOT / name) == expected,
            "Historical evidence changed: " + name,
        )

    print(f"PASS: {count}/{count} previous source fingerprints")

# 3. Verify the original UESTC document and specific fields.

require(zipfile.is_zipfile(FORM), "Invalid university Word form")

form_before = digest(FORM)

ns = {
    "w": (
        "http://schemas.openxmlformats.org/"
        "wordprocessingml/2006/main"
    )
}

with zipfile.ZipFile(FORM) as archive:
    document = ET.fromstring(
        archive.read("word/document.xml")
    )

paragraphs = []

for paragraph in document.findall(".//w:body//w:p", ns):
    content = "".join(
        text.text or ""
        for text in paragraph.findall(".//w:t", ns)
    ).strip()

    if content:
        paragraphs.append(content)

require(
    len(paragraphs) == 57,
    "University-form structure changed",
)

required_positions = {
    21: "Research Progress of Thesis",
    22: "Research Findings at Certain Stages",
    24: "Major Problems and Solutions",
    25: "Uncompleted research work",
    26: "What solutions should be taken",
    27: "Review Comments and Recommendation",
    28: "Supervisor",
    31: "Mid-term Evaluation Group",
}

for number, phrase in required_positions.items():
    require(
        phrase.casefold() in paragraphs[number - 1].casefold(),
        "University-form field mapping mismatch: "
        + str(number),
    )

require(
    "first author" in paragraphs[22].casefold()
    and "supervisor" in paragraphs[22].casefold(),
    "Research-output eligibility instructions changed",
)

# 4. Read the previously verified research evidence.

audit = json.loads(AUDIT.read_text(encoding="utf-8"))

verification = (
    ROOT / "outputs/day16/02_midterm_evidence_verification.txt"
).read_text(encoding="utf-8")

require(
    "DAY 16 BLOCK 1 INDEPENDENT VERIFICATION: PASS"
    in verification,
    "Independent Block 1 evidence verification missing",
)

require(
    "Independent negative tests: 21/21 PASS"
    in verification,
    "Negative-test record incomplete",
)

require(
    audit["form_sha256"] == form_before,
    "Original university form differs from evidence audit",
)

for name, expected in audit["source_file_sha256"].items():
    require(
        digest(ROOT / name) == expected,
        "Block 1 evidence source changed: " + name,
    )

require(
    audit["historical_state_count"] == 5
    and audit["historical_seed_count"] == 3
    and audit["historical_paired_group_count"] == 15
    and audit["historical_comparison_rows"] == 165,
    "Historical evidence population mismatch",
)

require(
    audit["real_checkpoint_first_action_inferences"] == 11,
    "Incorrect real-checkpoint experiment count",
)

for key in (
    "trained_adapter_demonstrated",
    "trained_adapter_improvement_demonstrated",
    "heldout_generalization_demonstrated",
    "full_benchmark_success_demonstrated",
    "review_completed_by_this_audit",
    "official_form_submitted_by_this_audit",
):
    require(
        audit[key] is False,
        "Unsupported claim in evidence audit: " + key,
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
    "Additional experimental execution unexpectedly recorded",
)

semantic = audit["historical_semantic_mean"]
surface = audit["historical_surface_mean"]
three = audit["three_control_contrast"]
two = audit["filtered_two_control_contrast"]

measures = audit["real_checkpoint_measurements"]

# 5. Prepare only the appropriate student-authored sections.

narrative = f"""# UESTC Midterm — Research Sections (Working Draft)

**Thesis:** Improving Causal Reasoning–Action Faithfulness in
Vision–Language–Action Models for Robotic Manipulation

**Scheduled research day:** October 1, 2026

**Draft prepared during catch-up:** October 2, 2026

**Research evidence checkpoint:** `73ccffa`

**Document status:** Student research draft for review.
Not an approved, signed, or submitted university form.

The following sections follow the original UESTC
international graduate student midterm evaluation form.
The numbered form locations are included for editing
guidance and are not intended to appear as university
evaluation decisions.

## Section 3 — Research Progress of Thesis

The central objective of this research is to investigate
whether the reasoning information associated with a
Vision–Language–Action (VLA) model is reflected faithfully
in its robotic actions. The work focuses on robotic
manipulation and examines the relationships among visual
observations, language instructions, structured reasoning,
and predicted robot actions.

The first stage established the research environment
for evaluating a pretrained SmolVLA policy and using
LIBERO-based robotic manipulation experiments. This
included investigation of the model's inference pathway,
first-action outputs, and short-horizon simulator
feasibility. The earlier simulator tests were engineering
checks; they did not establish benchmark task success.

The second stage developed a controlled diagnostic
protocol that compared changes to reasoning-related
prompt content against matched lexical controls.
The historical experiment used five archived initial
states and three sampling-noise seeds. This produced
165 first-action comparison records organized into
15 paired state/seed groups, rather than 165 independent
robotic trials.

Across the recorded comparisons, the mean first-action
L2 difference for the semantic intervention conditions
was {semantic:.10f}, compared with {surface:.10f}
for the matched-length lexical controls. The ordering
was not stable across all sampling-noise seeds.

Further sensitivity analysis demonstrated that the
choice of lexical control materially affected the
interpretation. The expected-state translation contrast
was {three:+.10f} against three controls, but became
{two:+.10f} after excluding the potentially
meaning-changing phrase 'ready gripping'.

The third stage implemented a separate structured
conditioning pathway for the pretrained VLA model,
using five input fields and an additive adapter interface.
Testing verified baseline preservation with a zero
adapter and controlled first-action sensitivity to a
fixed, nonzero, untrained probe.

In the archived real-checkpoint investigation, eleven
first-action inferences were recorded. The normalized
first-action L2 difference under fixed-probe activation
was {measures['normalized_probe_activation_l2']:.12f},
and the difference produced by changing one synthetic
categorical input was
{measures['normalized_reasoning_id_change_l2']:.12f}.
The inputs' intended semantic meanings have not been
independently validated.

Finally, the methodology and preliminary results were
consolidated into an integrated Paper 1 working
manuscript and independently reviewed for source
integrity, numerical consistency, and limitations.

These results provide an experimental foundation for
studying reasoning-conditioned robotic action generation.
They do not yet demonstrate improved learned causal
faithfulness, held-out generalization, or closed-loop
task-success performance.

## Section 4 — Research Findings at Certain Stages

**Administrative drafting status: PENDING VERIFICATION.**

The university form restricts this section to qualifying
research outputs, including eligible journal papers,
conference papers, patents, and research awards. It
specifies authorship restrictions and requires the
appropriate status to be identified for work that is
accepted, submitted, or intended for submission.

The currently verified project evidence establishes
a preliminary Paper 1 manuscript, experimental
records, and methodological development. It does not,
by itself, establish an eligible publication,
submission, acceptance, patent, or research award.

**Do not paste an unverified publication claim into
the official form.** Before completing this field,
confirm each qualifying output's bibliographic
details, authorship order, relationship to the thesis,
and documented publication or submission status.

The experimental findings described in Section 3
remain research progress and should not be
misrepresented as formally published results.

## Major Problems and Solutions — Item 1:
## Uncompleted Research Work and Technical Challenges

The main scientific objective remains incomplete:
the research has not yet demonstrated that learning
from meaningful structured reasoning information
improves the relationship between reasoning and
robotic action.

A principal methodological challenge is establishing
the semantics of the structured reasoning fields.
The fixed probe currently uses synthetic categorical
identifiers, and the recorded action differences
do not establish that these identifiers represent
correct or causally grounded reasoning.

A second challenge concerns experimental controls.
Some lexical changes can alter the intended meaning
of a manipulation instruction. The observed reversal
in the expected-state comparison shows the importance
of reviewing intervention and control semantics.

A third challenge is evaluation beyond action-vector
sensitivity. Differences measured at the first
predicted action do not establish that changes are
physically appropriate, that gripper actions have the
intended effect, or that complete manipulation tasks
are performed successfully.

Finally, a trained adapter, reliable reasoning
annotations, controlled held-out evaluation, and
multi-task closed-loop validation remain outstanding.

The available evidence does not independently establish
whether these remaining tasks represent departures
from an approved proposal timeline; that comparison
requires the approved proposal and its schedule.

## Major Problems and Solutions — Item 2:
## Proposed Solutions and Subsequent Research Plan

The next stage will first define and review the
meaning of each structured reasoning field. Reasoning
annotations will be developed with explicit links to
the visual observation, task instruction, intended
intermediate state, and robot action. Ambiguous
annotations and potentially meaning-changing lexical
controls will be identified and reviewed before use.

A reproducible adapter-training protocol will then be
specified. It will document the pretrained backbone,
which model parameters remain frozen, which adapter
parameters are trained, the training objective,
the input/output interfaces, and checkpoint
restoration requirements.

Training and evaluation data will be separated using
a leakage-safe protocol. The comparison will include
the original pretrained policy, the zero-adapter
control, an appropriately trained conditioning
adapter, and negative controls such as shuffled
reasoning identifiers where methodologically valid.

Evaluation will distinguish first-action sensitivity
from genuine reasoning–action faithfulness.
Measurements should examine whether action changes
are consistent with the intended task semantics,
rather than treating a larger action difference
as inherently more faithful.

After offline validation, eligible models will be
evaluated separately in multi-task closed-loop
robotic manipulation trials, reporting task-success
outcomes and relevant failure cases. These are
planned experiments; they have not been completed
as part of this midterm preparation.

Research claims, datasets, controls, metrics, and
experimental configurations will continue to be
recorded in reproducible manifests and verified
against the actual experiment outputs.

## Official Fields Reserved for Confirmation

The following information must not be inferred from
the experiment files: official proposal-approval
date, academic-credit compliance, student
identification details, or administrative approval.

Supervisor comments, evaluation dates and locations,
expert-group membership, voting results, conclusions,
signatures, and school approval remain reserved for
the authorized university reviewers.

No review, university approval, publication, or
official form submission is asserted by this draft.

## Source References (Keep for Research Review)

- `reports/midterm/2026-10-01_catchup_evidence_audit.md`
- `outputs/day16/01_midterm_evidence_audit.json`
- `outputs/day16/02_midterm_evidence_verification.txt`
- `papers/paper1/integrated_preliminary_manuscript_2026-09-30.md`
- `outputs/day15/07_results_recomputed_metrics.json`

**Research activity in this drafting block:**
No additional pretrained inference, adapter training,
or simulator actions.
"""

require(
    digest(FORM) == form_before,
    "Original university form changed during drafting",
)

source_hashes = {
    name: digest(ROOT / name)
    for name in SOURCES
}

save_new_or_identical(REPORT, narrative)

manifest = {
    "schema_version": "day16_block2_midterm_sections_v1",
    "scheduled_date": "2026-10-01",
    "actual_drafting_date": "2026-10-02",
    "starting_commit": head,
    "original_form_path": str(FORM.relative_to(ROOT)),
    "original_form_sha256": form_before,
    "draft_path": str(REPORT.relative_to(ROOT)),
    "draft_sha256": digest(REPORT),
    "source_file_sha256": source_hashes,
    "mapped_form_paragraphs": [21, 22, 23, 24, 25, 26],
    "historical_comparison_rows": 165,
    "historical_paired_groups": 15,
    "real_checkpoint_first_action_inferences": 11,
    "qualifying_publication_entry_confirmed": False,
    "official_review_completed": False,
    "official_submission_completed": False,
    "additional_model_inferences": 0,
    "additional_training_steps": 0,
    "additional_simulator_actions": 0,
}

save_new_or_identical(
    MANIFEST,
    json.dumps(
        manifest, indent=2, ensure_ascii=False
    ) + "\n",
)

print()
print("PASS: original form section mapping")
print("PASS: Block 1 independently verified research evidence")
print("PASS: historical action and control statistics")
print("PASS: untrained checkpoint-probe measurements")
print("PASS: publication and official-approval safeguards")
print("PASS: original Word document unchanged")
print("Additional inference/training/simulator actions: 0")
print("Research narrative:", REPORT.relative_to(ROOT))
print("Provenance manifest:", MANIFEST.relative_to(ROOT))
print("DAY 16 BLOCK 2 NARRATIVE GENERATION: PASS")
