"""
September 27 — Block 3.

Component-level analysis of the independently verified
three-seed reasoning-intervention dataset.

No model inference or simulator execution.
"""

import csv
import json

from itertools import combinations
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/day12"

SOURCE = OUTPUT / "03_multiseed_verified_aggregate.json"

SEMANTIC = [
    "target_entity_swap",
    "spatial_relation_reversal",
    "action_intention_reversal",
    "gripper_intention_change",
    "expected_state_change",
]

SURFACE = [
    "surface_q_advance",
    "surface_u_advance_gripper_open",
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
]

ORIGINAL = "subtask_paraphrase_control"

CONDITIONS = SEMANTIC + [ORIGINAL] + SURFACE

G_CONTROLS = [
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
]

SEEDS = [20260924, 20260925, 20260926]
STATES = list(range(5))


data = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

assert data["audit_passed"]
assert data["total_comparison_rows"] == 165

rows = data["comparison_rows"]

assert len(rows) == 165


def describe(values):
    values = np.asarray(values, dtype=np.float64)

    assert len(values) > 0
    assert np.isfinite(values).all()

    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "population_std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator <= 1e-12:
        return None

    return float(
        np.dot(a, b) / denominator
    )


indexed = {}

for row in rows:
    key = (
        int(row["seed"]),
        int(row["state_id"]),
        row["condition_id"],
    )

    assert key not in indexed

    diff = np.asarray(
        row["action_difference"],
        dtype=np.float64,
    )

    assert diff.shape == (7,)
    assert np.isfinite(diff).all()

    calculated = {
        "action_l2": np.linalg.norm(diff),
        "translation_l2": np.linalg.norm(diff[:3]),
        "rotation_l2": np.linalg.norm(diff[3:6]),
        "gripper_abs_difference": abs(diff[6]),
    }

    for metric, value in calculated.items():
        assert np.isclose(
            value,
            row[metric],
            rtol=0,
            atol=1e-9,
        ), key

    indexed[key] = {
        **row,
        "delta": diff,
    }


expected_keys = {
    (seed, state, condition)
    for seed in SEEDS
    for state in STATES
    for condition in CONDITIONS
}

assert set(indexed) == expected_keys


# ============================================================
# Per-condition component diagnostics
# ============================================================

summaries = {}
csv_rows = []

print("=" * 78)
print("SEPTEMBER 27 — BLOCK 3")
print("FIELD-AWARE ACTION-COMPONENT DIAGNOSTICS")
print("=" * 78)


for condition in CONDITIONS:
    selected = [
        indexed[(seed, state, condition)]
        for seed in SEEDS
        for state in STATES
    ]

    differences = np.stack(
        [item["delta"] for item in selected],
        axis=0,
    )

    translation_norms = np.linalg.norm(
        differences[:, :3],
        axis=1,
    )

    rotation_norms = np.linalg.norm(
        differences[:, 3:6],
        axis=1,
    )

    signed_gripper = differences[:, 6]

    gripper_zero = np.isclose(
        signed_gripper,
        0.0,
        rtol=0,
        atol=1e-12,
    )

    # Compare translation-difference directions across seeds
    # for the SAME archived state and SAME condition.
    cross_seed_cosines = []

    for state in STATES:
        for seed_a, seed_b in combinations(SEEDS, 2):
            a = indexed[
                (seed_a, state, condition)
            ]["delta"][:3]

            b = indexed[
                (seed_b, state, condition)
            ]["delta"][:3]

            similarity = cosine(a, b)

            if similarity is not None:
                cross_seed_cosines.append(similarity)

    summary = {
        "condition_id": condition,
        "action_l2": describe(
            [item["action_l2"] for item in selected]
        ),
        "translation_l2": describe(translation_norms),
        "rotation_l2": describe(rotation_norms),
        "gripper_abs": describe(np.abs(signed_gripper)),
        "gripper_signed": describe(signed_gripper),
        "gripper_positive_count": int(
            np.sum(signed_gripper > 1e-12)
        ),
        "gripper_negative_count": int(
            np.sum(signed_gripper < -1e-12)
        ),
        "gripper_exact_zero_count": int(gripper_zero.sum()),
        "mean_translation_delta_xyz": (
            differences[:, :3].mean(axis=0).tolist()
        ),
        "mean_rotation_delta_xyz": (
            differences[:, 3:6].mean(axis=0).tolist()
        ),
        "cross_seed_translation_cosine": (
            describe(cross_seed_cosines)
            if cross_seed_cosines
            else None
        ),
        "cross_seed_opposing_translation_pairs": int(
            sum(value < 0 for value in cross_seed_cosines)
        ),
    }

    summaries[condition] = summary

    csv_rows.append({
        "condition_id": condition,
        "action_l2_mean": summary["action_l2"]["mean"],
        "translation_l2_mean": summary["translation_l2"]["mean"],
        "rotation_l2_mean": summary["rotation_l2"]["mean"],
        "gripper_abs_mean": summary["gripper_abs"]["mean"],
        "gripper_signed_mean": summary["gripper_signed"]["mean"],
        "gripper_positive": summary["gripper_positive_count"],
        "gripper_negative": summary["gripper_negative_count"],
        "gripper_zero": summary["gripper_exact_zero_count"],
        "translation_cosine_mean": (
            summary["cross_seed_translation_cosine"]["mean"]
            if summary["cross_seed_translation_cosine"]
            else ""
        ),
        "opposing_translation_pairs": (
            summary["cross_seed_opposing_translation_pairs"]
        ),
    })

    print(f"\n{condition}")
    print(
        "  Action L2 mean:",
        f"{summary['action_l2']['mean']:.10f}",
    )
    print(
        "  Translation L2 mean:",
        f"{summary['translation_l2']['mean']:.10f}",
    )
    print(
        "  Rotation L2 mean:",
        f"{summary['rotation_l2']['mean']:.10f}",
    )
    print(
        "  Absolute gripper difference mean:",
        f"{summary['gripper_abs']['mean']:.10f}",
    )
    print(
        "  Signed gripper mean:",
        f"{summary['gripper_signed']['mean']:+.10f}",
    )
    print(
        "  Gripper signs (+/-/zero):",
        summary["gripper_positive_count"],
        summary["gripper_negative_count"],
        summary["gripper_exact_zero_count"],
    )

    direction = summary["cross_seed_translation_cosine"]

    if direction:
        print(
            "  Cross-seed translation cosine mean:",
            f"{direction['mean']:.6f}",
        )
        print(
            "  Cross-seed opposing-direction pairs:",
            summary["cross_seed_opposing_translation_pairs"],
            "/",
            direction["count"],
        )


# ============================================================
# Exploratory field-level paired comparisons
# ============================================================

field_comparisons = []

for seed in SEEDS:
    for state in STATES:

        def value(condition):
            return indexed[
                (seed, state, condition)
            ]["translation_l2"]

        action_semantic = value(
            "action_intention_reversal"
        )

        u_surface = value(
            "surface_u_advance_gripper_open"
        )

        expected_semantic = value(
            "expected_state_change"
        )

        g_surface_mean = float(
            np.mean([
                value(condition)
                for condition in G_CONTROLS
            ])
        )

        field_comparisons.append({
            "seed": seed,
            "state_id": state,
            "action_intention_translation_l2":
                action_semantic,
            "u_surface_translation_l2":
                u_surface,
            "action_intention_minus_u_surface":
                action_semantic - u_surface,
            "expected_state_translation_l2":
                expected_semantic,
            "g_surface_translation_mean":
                g_surface_mean,
            "expected_state_minus_g_surface_mean":
                expected_semantic - g_surface_mean,
        })


field_aggregate = {}

for key in [
    "action_intention_minus_u_surface",
    "expected_state_minus_g_surface_mean",
]:

    values = [row[key] for row in field_comparisons]

    field_aggregate[key] = {
        **describe(values),
        "positive_count": int(
            sum(value > 0 for value in values)
        ),
        "negative_count": int(
            sum(value < 0 for value in values)
        ),
        "zero_count": int(
            sum(value == 0 for value in values)
        ),
    }


print("\n" + "=" * 78)
print("EXPLORATORY FIELD-LEVEL COMPARISONS")
print("=" * 78)

for key, result in field_aggregate.items():
    print(f"\n{key}")
    print("  Mean difference:", result["mean"])
    print(
        "  Paired signs (+/-/zero):",
        result["positive_count"],
        result["negative_count"],
        result["zero_count"],
    )


# ============================================================
# Save reproducible reports
# ============================================================

report = {
    "calendar_date": "2026-09-27",
    "block": 3,
    "stage": "field_component_diagnostics",
    "source_file": str(SOURCE),
    "num_state_seed_groups": 15,
    "num_comparison_rows": 165,
    "condition_summaries": summaries,
    "field_comparisons": field_comparisons,
    "field_aggregate": field_aggregate,
    "interpretation_limits": [
        "Positive or negative gripper deltas are not yet assigned "
        "physical opening/closing meaning.",
        "Translation-difference direction is not independently "
        "validated as movement toward or away from the object.",
        "The cosine statistic measures cross-seed consistency "
        "of action differences, not semantic correctness.",
        "Translation, rotation, and gripper values have different "
        "physical scales and should not be interpreted as "
        "interchangeable physical quantities.",
        "The u_t lexical control changes a movement word, not "
        "the gripper-open/closed attribute; it is not a matched "
        "gripper-intention control.",
        "The atomic interventions can contradict the unchanged "
        "base task and other reasoning fields.",
        "Repeated states and seeds are paired observations, "
        "not independent population samples.",
    ],
}

json_path = OUTPUT / "04_field_component_diagnostics.json"

json_path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

csv_path = OUTPUT / "04_field_component_summary.csv"

with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        lineterminator="\n",
        fieldnames=list(csv_rows[0]),
    )

    writer.writeheader()
    writer.writerows(csv_rows)


field_path = OUTPUT / "04_field_paired_comparisons.csv"

with field_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        lineterminator="\n",
        fieldnames=list(field_comparisons[0]),
    )

    writer.writeheader()
    writer.writerows(field_comparisons)


print("\n" + "=" * 78)
print("FINAL DIAGNOSTIC VALIDATION")
print("=" * 78)

print("State/seed groups:", 15)
print("Verified comparison rows:", len(indexed))
print("Conditions analyzed:", len(summaries))

print("\nJSON:", json_path)
print("Component CSV:", csv_path)
print("Field-comparison CSV:", field_path)

print("\nFIELD-COMPONENT ANALYSIS: PASS")
