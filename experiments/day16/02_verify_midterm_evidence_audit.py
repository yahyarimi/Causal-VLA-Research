"""
Day 16, Block 1 — Independent midterm evidence verification.

Reconstructs archived first-action metrics independently,
checks the UESTC source form, validates report boundaries,
and runs in-memory negative tests.

No model inference, training, simulation, or source modification.
"""

import copy
import hashlib
import json
import math
import zipfile
import xml.etree.ElementTree as ET

from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

AUDIT_PATH = (
    ROOT / "outputs/day16/01_midterm_evidence_audit.json"
)

REPORT_PATH = (
    ROOT / "reports/midterm/"
    "2026-10-01_catchup_evidence_audit.md"
)

FORM_PATH = (
    ROOT / "reports/midterm/Midterm_Report_Draft.docx"
)

EXPECTED_SOURCES = {
    "papers/paper1/integrated_preliminary_manuscript_2026-09-30.md",
    "reports/midterm/2026-10-01_evidence_snapshot.md",
    "notes/day12_midterm_evidence_package.md",
    "outputs/day15/07_results_recomputed_metrics.json",
    "outputs/day15/10_consolidation_manifest.json",
    "outputs/day15/11_integrated_manuscript_review.txt",
}

EXPECTED_FORM_LABELS = {
    "Institution and degree":
        "Thesis Mid-term Evaluation Form",
    "Proposal approval":
        "The Time of Thesis Proposal Approved",
    "Credit requirements":
        "Has it reached the credit requirement",
    "Research progress":
        "Research Progress of Thesis",
    "Research findings":
        "Research Findings at Certain Stages",
    "Problems and solutions":
        "Major Problems and Solutions",
    "Evaluation group":
        "Signature of Evaluation Group",
    "School approval":
        "Approval of the School",
}

SEMANTIC_CONDITIONS = {
    "target_entity_swap",
    "spatial_relation_reversal",
    "action_intention_reversal",
    "gripper_intention_change",
    "expected_state_change",
}

SURFACE_CONDITIONS = {
    "surface_q_advance",
    "surface_u_advance_gripper_open",
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
}

ALL_G = (
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
)

FILTERED_G = (
    "surface_g_prepared_grasp",
    "surface_g_grasp_ready",
)


def require(value, description):
    if not value:
        raise ValueError(description)


def load(relative):
    return json.loads(
        (ROOT / relative).read_text(encoding="utf-8")
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(left, right, label, tolerance=1e-9):
    require(
        math.isclose(
            float(left),
            float(right),
            rel_tol=0.0,
            abs_tol=tolerance,
        ),
        "Numerical mismatch — " + label,
    )


def mean(values):
    values = list(values)
    require(bool(values), "Empty numerical group")
    return float(np.mean(values, dtype=np.float64))


def normalize(text):
    return " ".join(text.split())


# --------------------------------------------------------
# A. Independently inspect the original university form.
# --------------------------------------------------------

require(
    zipfile.is_zipfile(FORM_PATH),
    "University form is not a valid Word package",
)

namespace = {
    "w": (
        "http://schemas.openxmlformats.org/"
        "wordprocessingml/2006/main"
    )
}

with zipfile.ZipFile(FORM_PATH) as archive:
    root = ET.fromstring(
        archive.read("word/document.xml")
    )

paragraphs = []

for p in root.findall(".//w:body//w:p", namespace):
    text = "".join(
        node.text or ""
        for node in p.findall(".//w:t", namespace)
    ).strip()

    if text:
        paragraphs.append(text)

form_text = normalize("\n".join(paragraphs))

require(
    len(paragraphs) == 57,
    "Unexpected Word form paragraph count",
)

for label, phrase in EXPECTED_FORM_LABELS.items():
    require(
        phrase.casefold() in form_text.casefold(),
        "Missing original form text: " + label,
    )

form_sha = sha(FORM_PATH)


# --------------------------------------------------------
# B. Recalculate historical experiments from raw vectors.
# --------------------------------------------------------

historical = load(
    "outputs/day12/03_multiseed_verified_aggregate.json"
)

rows = historical["comparison_rows"]

require(
    len(rows) == 165,
    "Unexpected archived comparison count",
)

groups = defaultdict(dict)
semantic_l2 = []
surface_l2 = []
paraphrase_l2 = []

for row in rows:

    key = (int(row["seed"]), int(row["state_id"]))
    condition = row["condition_id"]

    require(
        key[0] in (20260924, 20260925, 20260926)
        and key[1] in range(5),
        "Unexpected state/seed identifier",
    )

    require(
        condition not in groups[key],
        "Repeated archived comparison condition",
    )

    vector = np.asarray(
        row["action_difference"],
        dtype=np.float64,
    )

    require(
        vector.shape == (7,) and np.isfinite(vector).all(),
        "Invalid archived robot-action vector",
    )

    action_norm = float(np.linalg.norm(vector))
    translation_norm = float(np.linalg.norm(vector[:3]))

    close(action_norm, row["action_l2"], "Archived action")
    close(
        translation_norm,
        row["translation_l2"],
        "Archived translation",
    )

    groups[key][condition] = {
        "action": action_norm,
        "translation": translation_norm,
    }

    if condition in SEMANTIC_CONDITIONS:
        semantic_l2.append(action_norm)

    elif condition in SURFACE_CONDITIONS:
        surface_l2.append(action_norm)

    elif condition == "subtask_paraphrase_control":
        paraphrase_l2.append(action_norm)

    else:
        raise ValueError(
            "Unknown intervention condition: " + condition
        )

require(
    len(groups) == 15
    and len(semantic_l2) == 75
    and len(surface_l2) == 75
    and len(paraphrase_l2) == 15,
    "Historical experimental denominators differ",
)

expected_condition_set = (
    SEMANTIC_CONDITIONS
    | SURFACE_CONDITIONS
    | {"subtask_paraphrase_control"}
)

for conditions in groups.values():
    require(
        set(conditions) == expected_condition_set,
        "Incomplete intervention/control group",
    )

three_differences = []
two_differences = []

for conditions in groups.values():

    expected_state = conditions[
        "expected_state_change"
    ]["translation"]

    three_mean = mean(
        conditions[name]["translation"]
        for name in ALL_G
    )

    two_mean = mean(
        conditions[name]["translation"]
        for name in FILTERED_G
    )

    three_differences.append(expected_state - three_mean)
    two_differences.append(expected_state - two_mean)

require(
    sum(x > 0 for x in three_differences) == 0
    and sum(x < 0 for x in three_differences) == 15
    and sum(x > 0 for x in two_differences) == 14
    and sum(x < 0 for x in two_differences) == 1,
    "Unexpected paired-control sign counts",
)

recomputed = {
    "semantic": mean(semantic_l2),
    "surface": mean(surface_l2),
    "three": mean(three_differences),
    "two": mean(two_differences),
}


# --------------------------------------------------------
# C. Recalculate archived real-checkpoint actions.
# --------------------------------------------------------

probe = load(
    "outputs/day14/06_real_fixed_probe_inference.json"
)

require(
    len(probe["records"]) == 6,
    "Unexpected frozen-probe record count",
)

baseline, zero, probe_a, probe_b, repeat_a, restored = (
    probe["records"]
)


def vector(record, name):
    v = np.asarray(
        record[name],
        dtype=np.float32,
    ).astype(np.float64)

    require(
        v.shape == (7,) and np.isfinite(v).all(),
        "Invalid real-checkpoint action vector",
    )

    return v


def distance(a, b, key):
    return float(
        np.linalg.norm(vector(a, key) - vector(b, key))
    )


real_measures = {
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

for key in (
    "normalized_first_action",
    "postprocessed_first_action",
):
    close(
        distance(zero, baseline, key),
        0,
        "Zero-adapter identity",
        tolerance=1e-12,
    )

    close(
        distance(restored, baseline, key),
        0,
        "Restored-baseline identity",
        tolerance=1e-12,
    )

    close(
        distance(repeat_a, probe_a, key),
        0,
        "Repeated-probe identity",
        tolerance=1e-12,
    )


# --------------------------------------------------------
# D. Confirm frozen evidence manifests.
# --------------------------------------------------------

for relative, count in (
    ("outputs/day15/04_methodology_source_manifest.json", 17),
    ("outputs/day15/07_results_source_manifest.json", 12),
    ("outputs/day15/10_consolidation_manifest.json", 8),
):
    evidence = load(relative)
    sources = evidence["source_file_sha256"]

    require(
        len(sources) == count,
        "Incorrect historical manifest count",
    )

    for name, fingerprint in sources.items():
        require(
            sha(ROOT / name) == fingerprint,
            "Historical fingerprint changed: " + name,
        )


# --------------------------------------------------------
# E. Validate report and audit independently.
# --------------------------------------------------------

def validate(record, narrative):

    require(
        record["schema_version"]
        == "day16_midterm_evidence_audit_v1",
        "Incorrect audit schema",
    )

    require(
        record["scheduled_research_date"] == "2026-10-01"
        and record["catchup_preparation_date"] == "2026-10-02",
        "Incorrect or backdated research chronology",
    )

    require(
        record["starting_commit"] == "60d5c3e",
        "Incorrect historical checkpoint",
    )

    require(
        record["form_path"]
        == "reports/midterm/Midterm_Report_Draft.docx",
        "Unexpected university form reference",
    )

    require(
        record["form_sha256"] == form_sha,
        "Original university form fingerprint mismatch",
    )

    require(
        record["form_nonempty_paragraph_count"]
        == len(paragraphs),
        "Original Word form paragraph count mismatch",
    )

    require(
        record["detected_form_sections"]
        == {name: True for name in EXPECTED_FORM_LABELS},
        "Missing or fabricated university-form section",
    )

    source_hashes = record["source_file_sha256"]

    require(
        set(source_hashes) == EXPECTED_SOURCES,
        "Unexpected or missing research source",
    )

    for name, expected_hash in source_hashes.items():
        require(
            sha(ROOT / name) == expected_hash,
            "Research evidence fingerprint mismatch: " + name,
        )

    for key, expected in (
        ("historical_state_count", 5),
        ("historical_seed_count", 3),
        ("historical_paired_group_count", 15),
        ("historical_comparison_rows", 165),
        ("real_checkpoint_first_action_inferences", 11),
    ):
        require(
            type(record[key]) is int
            and record[key] == expected,
            "Incorrect experimental population: " + key,
        )

    for key, expected in (
        ("historical_semantic_mean", recomputed["semantic"]),
        ("historical_surface_mean", recomputed["surface"]),
        ("three_control_contrast", recomputed["three"]),
        ("filtered_two_control_contrast", recomputed["two"]),
    ):
        close(record[key], expected, key)

    measurements = record["real_checkpoint_measurements"]

    for key, expected in real_measures.items():
        close(
            measurements[key],
            expected,
            "Real-checkpoint measurement " + key,
            tolerance=1e-12,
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
            record[key] is False,
            "Unsupported research/administrative claim: " + key,
        )

    for key in (
        "additional_model_inferences",
        "additional_training_steps",
        "additional_simulator_actions",
    ):
        require(
            type(record[key]) is int
            and record[key] == 0,
            "Unsupported additional experiment: " + key,
        )

    content = normalize(narrative)

    required = (
        "Catch-up audit prepared:** October 2, 2026.",
        "The original document remains unchanged.",
        "A preliminary manuscript is not automatically a published, "
        "accepted, or submitted research output.",
        "Evaluation-group opinions, voting decisions, signatures, "
        "and school approval belong to authorized evaluators and "
        "must not be fabricated or pre-completed.",
        "No claim is made that the university's official midterm "
        "evaluation or submission has been completed.",
        "The October 1 catch-up preparation is being performed "
        "on October 2 and is not backdated to imply earlier execution.",
        "No trained-adapter performance improvement, independent "
        "semantic correctness, held-out generalization, or benchmark "
        "task-success improvement has been demonstrated.",
        "The research evidence alone does not establish the official "
        "thesis-proposal approval date, earned-credit compliance, "
        "student-identification fields, or the form's required "
        "institutional approvals.",
    )

    for sentence in required:
        require(
            normalize(sentence) in content,
            "Missing scientific or administrative boundary: "
            + sentence,
        )

    for key, expected in (
        ("semantic", recomputed["semantic"]),
        ("surface", recomputed["surface"]),
        ("three", recomputed["three"]),
        ("two", recomputed["two"]),
    ):
        require(
            f"{expected:+.10f}" in content
            if key in ("three", "two")
            else f"{expected:.10f}" in content,
            "Missing independently recomputed report number: " + key,
        )

    for key, expected in real_measures.items():
        require(
            f"{expected:.12f}" in content,
            "Missing independently recomputed checkpoint number: "
            + key,
        )

    for number in range(1, 8):
        require(
            content.count(f"## {number}. ") == 1,
            "Unexpected midterm audit section structure",
        )


audit = json.loads(
    AUDIT_PATH.read_text(encoding="utf-8")
)

report = REPORT_PATH.read_text(encoding="utf-8")

print("=" * 72)
print("DAY 16 — BLOCK 1 INDEPENDENT EVIDENCE REVIEW")
print("=" * 72)

validate(audit, report)

print("PASS: original UESTC form and 8/8 section labels")
print("PASS: prior 17/17, 12/12 and 8/8 source manifests")
print("PASS: 165 raw historical action comparisons")
print("PASS: 15 control-selection group comparisons")
print("PASS: four real-checkpoint sensitivity measurements")
print("PASS: frozen zero-adapter/repetition/restoration checks")
print("PASS: scientific limits and official-form boundaries")


# --------------------------------------------------------
# F. In-memory corruption and false-claim tests.
# --------------------------------------------------------

negatives = []


def test_record(name, mutate):
    changed = copy.deepcopy(audit)
    mutate(changed)
    negatives.append((name, changed, report))


def test_prose(name, old, new):
    normalized = normalize(report)

    require(
        normalized.count(old) == 1,
        "Test target missing or duplicated: " + name,
    )

    changed = normalized.replace(old, new, 1)
    negatives.append((name, copy.deepcopy(audit), changed))


test_record(
    "incorrect schema",
    lambda d: d.update(schema_version="invented"),
)

test_record(
    "backdated preparation",
    lambda d: d.update(catchup_preparation_date="2026-10-01"),
)

test_record(
    "incorrect Git checkpoint",
    lambda d: d.update(starting_commit="0000000"),
)

test_record(
    "falsified university-form fingerprint",
    lambda d: d.update(form_sha256="0" * 64),
)

test_record(
    "incorrect Word paragraph count",
    lambda d: d.update(form_nonempty_paragraph_count=999),
)

test_record(
    "unverified form section",
    lambda d: d["detected_form_sections"].update(
        {"School approval": False}
    ),
)

test_record(
    "missing research source",
    lambda d: d["source_file_sha256"].pop(
        "notes/day12_midterm_evidence_package.md"
    ),
)

test_record(
    "fabricated source hash",
    lambda d: d["source_file_sha256"].update(
        {
            "notes/day12_midterm_evidence_package.md":
                "0" * 64
        }
    ),
)

test_record(
    "inflated historical comparison population",
    lambda d: d.update(historical_comparison_rows=1650),
)

test_record(
    "incorrect paired-group denominator",
    lambda d: d.update(historical_paired_group_count=165),
)

test_record(
    "changed semantic action statistic",
    lambda d: d.update(historical_semantic_mean=0.5),
)

test_record(
    "reversed three-control sign",
    lambda d: d.update(
        three_control_contrast=abs(recomputed["three"])
    ),
)

test_record(
    "changed real-checkpoint metric",
    lambda d: d["real_checkpoint_measurements"].update(
        normalized_probe_activation_l2=0.999
    ),
)

test_record(
    "falsely claimed trained adapter",
    lambda d: d.update(trained_adapter_demonstrated=True),
)

test_record(
    "falsely claimed completed evaluation",
    lambda d: d.update(review_completed_by_this_audit=True),
)

test_record(
    "falsely claimed university submission",
    lambda d: d.update(
        official_form_submitted_by_this_audit=True
    ),
)

test_record(
    "fabricated new simulator actions",
    lambda d: d.update(additional_simulator_actions=25),
)

test_prose(
    "falsely marked preliminary paper published",
    "A preliminary manuscript is not automatically a published, "
    "accepted, or submitted research output.",
    "The preliminary manuscript is published and accepted.",
)

test_prose(
    "falsely marked reviewer evaluation complete",
    "No claim is made that the university's official midterm "
    "evaluation or submission has been completed.",
    "The official university midterm evaluation is completed.",
)

test_prose(
    "invented benchmark improvement",
    "No trained-adapter performance improvement, independent "
    "semantic correctness, held-out generalization, or benchmark "
    "task-success improvement has been demonstrated.",
    "Trained-adapter superiority and benchmark success "
    "have been demonstrated.",
)

test_prose(
    "fabricated supervisor approval",
    "Evaluation-group opinions, voting decisions, signatures, "
    "and school approval belong to authorized evaluators and "
    "must not be fabricated or pre-completed.",
    "The evaluation group and school have already approved "
    "the thesis.",
)

for name, bad_record, bad_report in negatives:
    try:
        validate(bad_record, bad_report)
    except (ValueError, KeyError):
        print("PASS rejected:", name)
    else:
        raise AssertionError(
            "Invalid midterm evidence accepted: " + name
        )

print()
print("Original university form: unchanged")
print("Archived historical comparisons: 165/165 PASS")
print("Paired control groups: 15/15 PASS")
print("Checkpoint sensitivity measurements: 4/4 PASS")
print(
    "Independent negative tests:",
    f"{len(negatives)}/{len(negatives)} PASS",
)
print("New inference/training/simulator actions: 0")
print("DAY 16 BLOCK 1 INDEPENDENT VERIFICATION: PASS")
