"""
September 27, Block 4 — manuscript evidence validation.

Recompute the principal manuscript values from archived experiment
artifacts. No model inference or simulator execution is performed.
"""

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/day12"

aggregate = json.loads(
    (OUT / "03_multiseed_verified_aggregate.json").read_text()
)

component = json.loads(
    (OUT / "04_field_component_diagnostics.json").read_text()
)

sensitivity = json.loads(
    (OUT / "06_field_control_sensitivity.json").read_text()
)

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

PARAPHRASE = "subtask_paraphrase_control"

EXPECTED = {
    20260924: (
        0.0409065803,
        0.0504610305,
        0.1364687031,
    ),
    20260925: (
        0.0679546025,
        0.0505103924,
        0.1407665747,
    ),
    20260926: (
        0.0291266587,
        0.0244598773,
        0.0833150061,
    ),
}

OVERALL = (
    0.0459959472,
    0.0418104334,
    0.1201834280,
)


def close(actual, expected, name):
    assert np.isclose(
        actual,
        expected,
        atol=1e-8,
        rtol=0,
    ), f"{name}: actual={actual}, expected={expected}"


assert aggregate["audit_passed"] is True
assert aggregate["total_comparison_rows"] == 165

rows = aggregate["comparison_rows"]

assert len(rows) == 165
assert len(SEMANTIC) == 5
assert len(SURFACE) == 5

seen = set()

for row in rows:
    key = (
        int(row["seed"]),
        int(row["state_id"]),
        row["condition_id"],
    )

    assert key not in seen
    seen.add(key)

assert len(seen) == 165


def grouped_mean(selected_rows):
    selected_rows = list(selected_rows)

    assert selected_rows
    return float(np.mean([
        float(r["action_l2"])
        for r in selected_rows
    ]))


print("=" * 72)
print("BLOCK 4 — MANUSCRIPT EVIDENCE VALIDATION")
print("=" * 72)

for seed, expected_values in EXPECTED.items():
    selected = [
        r for r in rows
        if int(r["seed"]) == seed
    ]

    assert len(selected) == 55

    calculated = (
        grouped_mean(
            r for r in selected
            if r["condition_id"] in SEMANTIC
        ),
        grouped_mean(
            r for r in selected
            if r["condition_id"] in SURFACE
        ),
        grouped_mean(
            r for r in selected
            if r["condition_id"] == PARAPHRASE
        ),
    )

    for label, actual, expected in zip(
        ("semantic", "surface", "paraphrase"),
        calculated,
        expected_values,
    ):
        close(actual, expected, f"{seed} {label}")

    print(
        f"PASS seed {seed}: "
        f"semantic={calculated[0]:.10f}, "
        f"surface={calculated[1]:.10f}, "
        f"paraphrase={calculated[2]:.10f}"
    )

actual_overall = (
    grouped_mean(
        r for r in rows
        if r["condition_id"] in SEMANTIC
    ),
    grouped_mean(
        r for r in rows
        if r["condition_id"] in SURFACE
    ),
    grouped_mean(
        r for r in rows
        if r["condition_id"] == PARAPHRASE
    ),
)

for label, actual, expected in zip(
    ("overall semantic", "overall surface", "overall paraphrase"),
    actual_overall,
    OVERALL,
):
    close(actual, expected, label)

assert component["num_state_seed_groups"] == 15
assert component["num_comparison_rows"] == 165
assert len(component["condition_summaries"]) == 11

expected_component = {
    "target_entity_swap": (0.0932873657, 0.0042113662),
    "spatial_relation_reversal": (0.0445587266, 0.0021710594),
    "action_intention_reversal": (0.0533194387, 0.0027283231),
    "gripper_intention_change": (0.0080148858, 0.0020518064),
    "expected_state_change": (0.0285572278, 0.0031981150),
}

for condition, (expected_translation, expected_gripper) in (
    expected_component.items()
):
    record = component["condition_summaries"][condition]

    close(
        record["translation_l2"]["mean"],
        expected_translation,
        f"{condition} translation",
    )

    close(
        record["gripper_abs"]["mean"],
        expected_gripper,
        f"{condition} gripper",
    )

print("PASS: all five semantic component-table rows")

assert sensitivity["num_paired_state_seed_groups"] == 15

all_three = sensitivity["three_control_comparison"]
two = sensitivity["two_control_comparison"]

close(
    all_three["mean"],
    -0.0126433839,
    "all three g controls",
)

close(
    two["mean"],
    0.0053330208,
    "two g controls",
)

assert (
    all_three["positive_count"],
    all_three["negative_count"],
) == (0, 15)

assert (
    two["positive_count"],
    two["negative_count"],
) == (14, 1)

print("PASS: g-control exclusion and paired sign counts")

for path in [
    ROOT / "papers/paper1/preliminary_methods_results_2026-09-27.md",
    ROOT / "notes/day12_midterm_evidence_package.md",
]:
    assert path.is_file() and path.stat().st_size > 1000
    print("PASS:", path.relative_to(ROOT))

print("MANUSCRIPT QUANTITATIVE EVIDENCE: PASS")
