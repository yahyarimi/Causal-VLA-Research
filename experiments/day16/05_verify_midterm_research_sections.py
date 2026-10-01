"""
Day 16 Block 2: independent UESTC midterm narrative verification.

Recomputes numerical results from archived action vectors,
checks the original form, draft structure and provenance,
and rejects corrupted or unsupported claims.

No inference, training, simulation, or original-form edits.
"""

import copy
import hashlib
import json
import math
import re
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DRAFT = ROOT / (
    "reports/midterm/2026-10-01_catchup_research_sections.md"
)

MANIFEST = ROOT / (
    "outputs/day16/04_midterm_sections_manifest.json"
)

FORM = ROOT / "reports/midterm/Midterm_Report_Draft.docx"

SOURCES = {
    "reports/midterm/Midterm_Report_Draft.docx",
    "outputs/day16/01_midterm_evidence_audit.json",
    "reports/midterm/2026-10-01_catchup_evidence_audit.md",
    "outputs/day16/02_midterm_evidence_verification.txt",
    "papers/paper1/integrated_preliminary_manuscript_2026-09-30.md",
    "outputs/day15/07_results_recomputed_metrics.json",
}

SEMANTIC = {
    "target_entity_swap",
    "spatial_relation_reversal",
    "action_intention_reversal",
    "gripper_intention_change",
    "expected_state_change",
}

SURFACE = {
    "surface_q_advance",
    "surface_u_advance_gripper_open",
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
}

ALL_CONTROLS = (
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
)

FILTERED_CONTROLS = (
    "surface_g_prepared_grasp",
    "surface_g_grasp_ready",
)

HEADINGS = (
    "## Section 3 — Research Progress of Thesis",
    "## Section 4 — Research Findings at Certain Stages",
    "## Major Problems and Solutions — Item 1:",
    "## Uncompleted Research Work and Technical Challenges",
    "## Major Problems and Solutions — Item 2:",
    "## Proposed Solutions and Subsequent Research Plan",
    "## Official Fields Reserved for Confirmation",
    "## Source References (Keep for Research Review)",
)


def require(condition, description):
    if not condition:
        raise ValueError(description)


def load(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def close(actual, expected, label, tolerance=1e-9):
    require(
        math.isclose(
            float(actual),
            float(expected),
            rel_tol=0.0,
            abs_tol=tolerance,
        ),
        "Incorrect measurement: " + label,
    )


def mean(values):
    values = list(values)
    require(bool(values), "Empty experimental group")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def normalize(text):
    return " ".join(text.split())


# --------------------------------------------------------
# 1. Inspect the original form independently.
# --------------------------------------------------------

require(zipfile.is_zipfile(FORM), "Invalid original Word form")

ns = {
    "w": (
        "http://schemas.openxmlformats.org/"
        "wordprocessingml/2006/main"
    )
}

with zipfile.ZipFile(FORM) as archive:
    doc = ET.fromstring(archive.read("word/document.xml"))

paragraphs = []

for paragraph in doc.findall(".//w:body//w:p", ns):
    value = "".join(
        item.text or ""
        for item in paragraph.findall(".//w:t", ns)
    ).strip()

    if value:
        paragraphs.append(value)

require(len(paragraphs) == 57, "Word form structure changed")

form_fields = {
    21: "Research Progress of Thesis",
    22: "Research Findings at Certain Stages",
    24: "Major Problems and Solutions",
    25: "Uncompleted research work",
    26: "What solutions should be taken",
    27: "Review Comments and Recommendation",
    28: "Supervisor",
    31: "Mid-term Evaluation Group",
}

for position, required in form_fields.items():
    require(
        required.casefold()
        in paragraphs[position - 1].casefold(),
        "Unexpected official form field",
    )

require(
    "first author" in paragraphs[22].casefold(),
    "Official authorship restriction missing",
)

form_hash = sha_file(FORM)


# --------------------------------------------------------
# 2. Independently reconstruct historical results.
# --------------------------------------------------------

archive = load(
    "outputs/day12/03_multiseed_verified_aggregate.json"
)

rows = archive["comparison_rows"]

require(len(rows) == 165, "Incorrect archived experiment size")

groups = defaultdict(dict)
semantic_values = []
surface_values = []
paraphrase_values = []

for row in rows:
    key = (int(row["seed"]), int(row["state_id"]))
    condition = row["condition_id"]

    require(
        key[0] in (20260924, 20260925, 20260926)
        and key[1] in range(5),
        "Unexpected archived state/seed group",
    )

    require(
        condition not in groups[key],
        "Duplicate experimental condition",
    )

    action = np.asarray(
        row["action_difference"],
        dtype=np.float64,
    )

    require(
        action.shape == (7,)
        and bool(np.isfinite(action).all()),
        "Invalid archived action vector",
    )

    action_l2 = float(np.linalg.norm(action))
    translation_l2 = float(np.linalg.norm(action[:3]))

    close(action_l2, row["action_l2"], "Archived action L2")
    close(
        translation_l2,
        row["translation_l2"],
        "Archived translation L2",
    )

    groups[key][condition] = {
        "action": action_l2,
        "translation": translation_l2,
    }

    if condition in SEMANTIC:
        semantic_values.append(action_l2)
    elif condition in SURFACE:
        surface_values.append(action_l2)
    elif condition == "subtask_paraphrase_control":
        paraphrase_values.append(action_l2)
    else:
        raise ValueError(
            "Unknown historical condition: " + condition
        )

require(
    len(groups) == 15
    and len(semantic_values) == 75
    and len(surface_values) == 75
    and len(paraphrase_values) == 15,
    "Incorrect historical comparison denominators",
)

expected_conditions = (
    SEMANTIC | SURFACE | {"subtask_paraphrase_control"}
)

three_differences = []
two_differences = []

for conditions in groups.values():
    require(
        set(conditions) == expected_conditions,
        "Incomplete paired comparison group",
    )

    expected_state = conditions[
        "expected_state_change"
    ]["translation"]

    three_differences.append(
        expected_state - mean(
            conditions[name]["translation"]
            for name in ALL_CONTROLS
        )
    )

    two_differences.append(
        expected_state - mean(
            conditions[name]["translation"]
            for name in FILTERED_CONTROLS
        )
    )

require(
    sum(x > 0 for x in three_differences) == 0
    and sum(x > 0 for x in two_differences) == 14,
    "Unexpected control-selection sign counts",
)

historical_means = {
    "semantic": mean(semantic_values),
    "surface": mean(surface_values),
    "three": mean(three_differences),
    "two": mean(two_differences),
}


# --------------------------------------------------------
# 3. Recompute actual checkpoint probe measurements.
# --------------------------------------------------------

probe = load(
    "outputs/day14/06_real_fixed_probe_inference.json"
)

require(
    len(probe["records"]) == 6,
    "Unexpected fixed-probe record count",
)

baseline, zero, probe_a, probe_b, repeat_a, restored = (
    probe["records"]
)


def vector(record, field):
    value = np.asarray(
        record[field], dtype=np.float32
    ).astype(np.float64)

    require(
        value.shape == (7,)
        and bool(np.isfinite(value).all()),
        "Invalid real-checkpoint action vector",
    )

    return value


def distance(left, right, field):
    return float(np.linalg.norm(
        vector(left, field) - vector(right, field)
    ))


checkpoint = {
    "normalized_probe_activation_l2": distance(
        probe_a, baseline, "normalized_first_action"
    ),
    "normalized_reasoning_id_change_l2": distance(
        probe_b, probe_a, "normalized_first_action"
    ),
    "postprocessed_probe_activation_l2": distance(
        probe_a, baseline, "postprocessed_first_action"
    ),
    "postprocessed_reasoning_id_change_l2": distance(
        probe_b, probe_a, "postprocessed_first_action"
    ),
}

for field in (
    "normalized_first_action",
    "postprocessed_first_action",
):
    for candidate in (zero, restored):
        close(
            distance(candidate, baseline, field),
            0.0,
            "Baseline restoration",
            tolerance=1e-12,
        )

    close(
        distance(repeat_a, probe_a, field),
        0.0,
        "Probe repeatability",
        tolerance=1e-12,
    )


# --------------------------------------------------------
# 4. Validate draft, research claims and provenance.
# --------------------------------------------------------

audit = load("outputs/day16/01_midterm_evidence_audit.json")


def validate(manifest, draft):

    require(
        manifest["schema_version"]
        == "day16_block2_midterm_sections_v1",
        "Invalid draft manifest schema",
    )

    require(
        manifest["starting_commit"] == "73ccffa",
        "Wrong Block 1 starting checkpoint",
    )

    require(
        manifest["scheduled_date"] == "2026-10-01"
        and manifest["actual_drafting_date"] == "2026-10-02",
        "Incorrect scheduled or actual work date",
    )

    require(
        manifest["original_form_path"]
        == "reports/midterm/Midterm_Report_Draft.docx",
        "Unexpected source Word form",
    )

    require(
        manifest["original_form_sha256"] == form_hash,
        "Original Word form fingerprint mismatch",
    )

    require(
        manifest["draft_path"]
        == "reports/midterm/2026-10-01_catchup_research_sections.md",
        "Unexpected working-draft location",
    )

    require(
        manifest["draft_sha256"] == sha_text(draft),
        "Research draft fingerprint mismatch",
    )

    require(
        set(manifest["source_file_sha256"]) == SOURCES,
        "Unexpected or missing evidence source",
    )

    for name, expected in manifest[
        "source_file_sha256"
    ].items():
        require(
            sha_file(ROOT / name) == expected,
            "Evidence source fingerprint mismatch: " + name,
        )

    require(
        manifest["mapped_form_paragraphs"]
        == [21, 22, 23, 24, 25, 26],
        "Incorrect original form mapping",
    )

    require(
        manifest["historical_comparison_rows"] == 165
        and manifest["historical_paired_groups"] == 15
        and manifest["real_checkpoint_first_action_inferences"] == 11,
        "Incorrect research population in draft manifest",
    )

    for key in (
        "qualifying_publication_entry_confirmed",
        "official_review_completed",
        "official_submission_completed",
    ):
        require(
            manifest[key] is False,
            "Unsupported publication or evaluation claim: " + key,
        )

    for key in (
        "additional_model_inferences",
        "additional_training_steps",
        "additional_simulator_actions",
    ):
        require(
            type(manifest[key]) is int
            and manifest[key] == 0,
            "Unsupported additional experiment: " + key,
        )

    require(
        audit["form_sha256"] == form_hash,
        "Block 1 form provenance changed",
    )

    for key, expected in (
        ("historical_semantic_mean", historical_means["semantic"]),
        ("historical_surface_mean", historical_means["surface"]),
        ("three_control_contrast", historical_means["three"]),
        ("filtered_two_control_contrast", historical_means["two"]),
    ):
        close(audit[key], expected, "Block 1 comparison: " + key)

    for key, expected in checkpoint.items():
        close(
            audit["real_checkpoint_measurements"][key],
            expected,
            "Block 1 checkpoint: " + key,
            tolerance=1e-12,
        )

    positions = []

    for heading in HEADINGS:
        require(
            draft.count(heading + "\n") == 1,
            "Missing or repeated form-aligned section: " + heading,
        )
        positions.append(draft.index(heading))

    require(
        positions == sorted(positions),
        "Midterm sections appear in the wrong order",
    )

    content = normalize(draft)

    numbers = (
        f"{historical_means['semantic']:.10f}",
        f"{historical_means['surface']:.10f}",
        f"{historical_means['three']:+.10f}",
        f"{historical_means['two']:+.10f}",
        f"{checkpoint['normalized_probe_activation_l2']:.12f}",
        f"{checkpoint['normalized_reasoning_id_change_l2']:.12f}",
    )

    for number in numbers:
        require(
            number in content,
            "Missing or altered independently recomputed number: "
            + number,
        )

    require(
        "165 first-action comparison records organized into "
        "15 paired state/seed groups, rather than 165 "
        "independent robotic trials." in content,
        "Historical comparison population is mischaracterized",
    )

    required = (
        "The ordering was not stable across all "
        "sampling-noise seeds.",
        "fixed, nonzero, untrained probe.",
        "The inputs' intended semantic meanings have "
        "not been independently validated.",
        "They do not yet demonstrate improved learned "
        "causal faithfulness, held-out generalization, "
        "or closed-loop task-success performance.",
        "The university form restricts this section "
        "to qualifying research outputs",
        "It does not, by itself, establish an eligible "
        "publication, submission, acceptance, patent, "
        "or research award.",
        "Before completing this field, confirm each "
        "qualifying output's bibliographic details, "
        "authorship order",
        "The available evidence does not independently "
        "establish whether these remaining tasks represent "
        "departures from an approved proposal timeline",
        "These are planned experiments; they have "
        "not been completed as part of this "
        "midterm preparation.",
        "No review, university approval, publication, "
        "or official form submission is asserted "
        "by this draft.",
        "No additional pretrained inference, "
        "adapter training, or simulator actions.",
    )

    for phrase in required:
        require(
            phrase in content,
            "Missing research or administrative qualification: "
            + phrase,
        )

    section_four = draft.split(HEADINGS[1], 1)[1].split(
        HEADINGS[2], 1
    )[0]

    require(
        "PENDING VERIFICATION" in section_four
        and "first author" not in section_four.lower()
        or "PENDING VERIFICATION" in section_four
        and "authorship" in section_four.lower(),
        "Research-output eligibility safeguard missing",
    )


manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

draft = DRAFT.read_text(encoding="utf-8")

print("=" * 74)
print("DAY 16 BLOCK 2 — INDEPENDENT NARRATIVE REVIEW")
print("=" * 74)

validate(manifest, draft)

print("PASS: original UESTC Word form and section mapping")
print("PASS: all six draft-source fingerprints")
print("PASS: 165 archived historical action comparisons")
print("PASS: 15 paired lexical-control groups")
print("PASS: all four checkpoint probe measurements")
print("PASS: zero-adapter and restored-baseline identity")
print("PASS: research and publication-status boundaries")
print("PASS: actual execution dates accurately recorded")


# --------------------------------------------------------
# 5. Deliberately corrupted in-memory negative tests.
# --------------------------------------------------------

negative_tests = []


def bad_record(label, mutation):
    changed = copy.deepcopy(manifest)
    mutation(changed)
    negative_tests.append((label, changed, draft))


def bad_text(label, old, new):
    parts = old.split()
    pattern = r"\s+".join(re.escape(part) for part in parts)

    matches = list(re.finditer(pattern, draft))

    require(
        len(matches) == 1,
        "Negative-test target missing or duplicated: " + label,
    )

    match = matches[0]

    changed_text = (
        draft[:match.start()]
        + new
        + draft[match.end():]
    )

    changed_manifest = copy.deepcopy(manifest)

    # Recompute the outer document fingerprint so content
    # validation, not just hashing, must reject the change.
    changed_manifest["draft_sha256"] = sha_text(changed_text)

    negative_tests.append(
        (label, changed_manifest, changed_text)
    )


bad_record(
    "wrong source checkpoint",
    lambda x: x.update(starting_commit="0000000"),
)

bad_record(
    "backdated catch-up drafting",
    lambda x: x.update(actual_drafting_date="2026-10-01"),
)

bad_record(
    "changed university form fingerprint",
    lambda x: x.update(original_form_sha256="0" * 64),
)

bad_record(
    "missing original evidence source",
    lambda x: x["source_file_sha256"].pop(
        "outputs/day15/07_results_recomputed_metrics.json"
    ),
)

bad_record(
    "changed source fingerprint",
    lambda x: x["source_file_sha256"].update({
        "outputs/day15/07_results_recomputed_metrics.json":
            "0" * 64
    }),
)

bad_record(
    "inflated historical trial count",
    lambda x: x.update(historical_comparison_rows=1000),
)

bad_record(
    "incorrect paired comparison count",
    lambda x: x.update(historical_paired_groups=165),
)

bad_record(
    "fabricated published result confirmation",
    lambda x: x.update(
        qualifying_publication_entry_confirmed=True
    ),
)

bad_record(
    "fabricated midterm approval",
    lambda x: x.update(official_review_completed=True),
)

bad_record(
    "fabricated official submission",
    lambda x: x.update(official_submission_completed=True),
)

bad_record(
    "fabricated additional simulator execution",
    lambda x: x.update(additional_simulator_actions=25),
)

bad_text(
    "altered semantic action mean",
    f"{historical_means['semantic']:.10f}",
    "0.9999999999",
)

bad_text(
    "reversed control-selection sign",
    f"{historical_means['three']:+.10f}",
    f"{abs(historical_means['three']):+.10f}",
)

bad_text(
    "altered checkpoint sensitivity result",
    f"{checkpoint['normalized_probe_activation_l2']:.12f}",
    "0.999999999999",
)

bad_text(
    "misrepresented paired observations as independent trials",
    "rather than 165 independent robotic trials.",
    "representing 165 independent robotic trials.",
)

bad_text(
    "falsely described fixed probe as trained",
    "fixed, nonzero, untrained probe.",
    "fully trained conditioning probe.",
)

bad_text(
    "invented publication evidence",
    "It does not, by itself, establish an eligible publication, "
    "submission, acceptance, patent, or research award.",
    "It establishes an accepted journal publication.",
)

bad_text(
    "invented benchmark improvement",
    "They do not yet demonstrate improved learned causal "
    "faithfulness, held-out generalization, or "
    "closed-loop task-success performance.",
    "They demonstrate learned causal faithfulness "
    "and improved benchmark task success.",
)

bad_text(
    "fabricated institutional approval",
    "No review, university approval, publication, "
    "or official form submission is asserted by this draft.",
    "The evaluation group and university have "
    "approved this thesis.",
)

bad_text(
    "removed pending status of research findings",
    "**Administrative drafting status: PENDING VERIFICATION.**",
    "**Administrative drafting status: APPROVED.**",
)

for label, invalid_manifest, invalid_text in negative_tests:
    try:
        validate(invalid_manifest, invalid_text)
    except (ValueError, KeyError):
        print("PASS rejected:", label)
    else:
        raise AssertionError(
            "Invalid midterm narrative was accepted: " + label
        )

require(
    sha_file(FORM) == form_hash,
    "Original university Word form changed",
)

print()
print("Draft-source fingerprints: 6/6 PASS")
print("Archived historical comparisons: 165/165 PASS")
print("Lexical-control groups: 15/15 PASS")
print("Real-checkpoint measurements: 4/4 PASS")
print(
    "Deliberate negative tests:",
    f"{len(negative_tests)}/{len(negative_tests)} PASS",
)
print("Original university Word form: unchanged")
print("Additional inference/training/simulator actions: 0")
print("DAY 16 BLOCK 2 INDEPENDENT VERIFICATION: PASS")
