"""
September 27 — Block 3 final sensitivity analysis.

Evaluate the effect of excluding the semantically ambiguous
g_t lexical control 'ready gripping'.

Also generate component-level research figures.

No model or simulator execution.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/day12"
FIGURES = OUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

SOURCE = OUT / "03_multiseed_verified_aggregate.json"
COMPONENT_SOURCE = OUT / "04_field_component_diagnostics.json"

EXPECTED = "expected_state_change"

G_CONTROLS = [
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
]

FILTERED_CONTROLS = [
    "surface_g_prepared_grasp",
    "surface_g_grasp_ready",
]

SEMANTIC = [
    "target_entity_swap",
    "spatial_relation_reversal",
    "action_intention_reversal",
    "gripper_intention_change",
    "expected_state_change",
]

SEEDS = [20260924, 20260925, 20260926]
STATES = list(range(5))


def mean(values):
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def summarize(values):
    values = np.asarray(values, dtype=np.float64)

    assert len(values) > 0
    assert np.isfinite(values).all()

    return {
        "count": len(values),
        "mean": float(values.mean()),
        "population_std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "max": float(values.max()),
        "positive_count": int(np.sum(values > 0)),
        "negative_count": int(np.sum(values < 0)),
        "zero_count": int(np.sum(values == 0)),
    }


source_bytes = SOURCE.read_bytes()

aggregate = json.loads(source_bytes)
components = json.loads(
    COMPONENT_SOURCE.read_text(encoding="utf-8")
)

assert aggregate["audit_passed"]
assert aggregate["total_comparison_rows"] == 165

assert components["num_comparison_rows"] == 165

indexed = {}

for row in aggregate["comparison_rows"]:
    key = (
        int(row["seed"]),
        int(row["state_id"]),
        row["condition_id"],
    )

    assert key not in indexed
    indexed[key] = row


def translation(seed, state, condition):
    return float(
        indexed[(seed, state, condition)]["translation_l2"]
    )


paired = []

for seed in SEEDS:
    for state in STATES:
        semantic = translation(seed, state, EXPECTED)

        all_controls = mean([
            translation(seed, state, condition)
            for condition in G_CONTROLS
        ])

        filtered_controls = mean([
            translation(seed, state, condition)
            for condition in FILTERED_CONTROLS
        ])

        paired.append({
            "seed": seed,
            "state_id": state,
            "expected_state_translation_l2": semantic,
            "three_g_controls_mean": all_controls,
            "two_g_controls_mean": filtered_controls,
            "semantic_minus_three_controls":
                semantic - all_controls,
            "semantic_minus_two_controls":
                semantic - filtered_controls,
            "excluded_control_translation_l2":
                translation(
                    seed,
                    state,
                    "surface_g_ready_gripping",
                ),
        })

assert len(paired) == 15


# Check independently against the previously archived
# three-control field-level comparison.
prior = {
    (
        int(row["seed"]),
        int(row["state_id"]),
    ): row
    for row in components["field_comparisons"]
}

assert len(prior) == 15

for row in paired:
    old = prior[(row["seed"], row["state_id"])]

    assert np.isclose(
        row["semantic_minus_three_controls"],
        old["expected_state_minus_g_surface_mean"],
        rtol=0,
        atol=1e-10,
    )


all_differences = [
    row["semantic_minus_three_controls"]
    for row in paired
]

filtered_differences = [
    row["semantic_minus_two_controls"]
    for row in paired
]

all_summary = summarize(all_differences)
filtered_summary = summarize(filtered_differences)

per_seed = {}

for seed in SEEDS:
    selected = [
        row for row in paired
        if row["seed"] == seed
    ]

    per_seed[str(seed)] = {
        "three_control_difference": summarize([
            row["semantic_minus_three_controls"]
            for row in selected
        ]),
        "two_control_difference": summarize([
            row["semantic_minus_two_controls"]
            for row in selected
        ]),
    }


# ============================================================
# Save machine-readable results.
# ============================================================

report = {
    "calendar_date": "2026-09-27",
    "block": 3,
    "analysis": "ambiguous_g_control_exclusion",
    "source_sha256": hashlib.sha256(
        source_bytes
    ).hexdigest(),
    "num_paired_state_seed_groups": 15,
    "all_three_controls": G_CONTROLS,
    "filtered_two_controls": FILTERED_CONTROLS,
    "excluded_control": "surface_g_ready_gripping",
    "exclusion_reason": (
        "The phrase 'ready gripping' may express an ongoing "
        "gripping state rather than semantic equivalence to "
        "'ready grasp'. This is a sensitivity analysis, not "
        "proof that the remaining controls are equivalent."
    ),
    "three_control_comparison": all_summary,
    "two_control_comparison": filtered_summary,
    "per_seed": per_seed,
    "paired_rows": paired,
    "interpretation_limits": [
        "This is a descriptive sensitivity analysis.",
        "No statistical independence is assumed for the 15 pairs.",
        "Semantic equivalence has not been independently rated.",
        "The expected-state intervention conflicts with other "
        "unchanged parts of the factual instruction.",
        "Translation action differences do not establish "
        "physically correct target-relative motion.",
        "No simulator actions or additional model inferences "
        "were performed.",
    ],
}

json_path = OUT / "06_field_control_sensitivity.json"

json_path.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

csv_path = OUT / "06_field_control_sensitivity.csv"

with csv_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(
        handle,
        lineterminator="\n",
        fieldnames=list(paired[0]),
    )
    writer.writeheader()
    writer.writerows(paired)


# ============================================================
# Figure 1: Semantic translation-component sensitivity.
# ============================================================

names = [
    "Target entity",
    "Spatial relation",
    "Action intention",
    "Gripper intention",
    "Expected state",
]

translation_means = [
    components["condition_summaries"][condition][
        "translation_l2"
    ]["mean"]
    for condition in SEMANTIC
]

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.bar(names, translation_means)

ax.set_ylabel("Mean translation-component difference (L2)")
ax.set_title("Semantic interventions: translation response")
ax.tick_params(axis="x", labelrotation=25)

fig.tight_layout()

translation_figure = (
    FIGURES / "06_semantic_translation_components.png"
)

fig.savefig(translation_figure, dpi=180)
plt.close(fig)


# ============================================================
# Figure 2: Semantic gripper-component sensitivity.
# ============================================================

gripper_means = [
    components["condition_summaries"][condition][
        "gripper_abs"
    ]["mean"]
    for condition in SEMANTIC
]

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.bar(names, gripper_means)

ax.set_ylabel("Mean absolute seventh-component difference")
ax.set_title("Semantic interventions: gripper-command response")
ax.tick_params(axis="x", labelrotation=25)

fig.tight_layout()

gripper_figure = (
    FIGURES / "06_semantic_gripper_components.png"
)

fig.savefig(gripper_figure, dpi=180)
plt.close(fig)


# ============================================================
# Figure 3: Paired g_t control-exclusion sensitivity.
# ============================================================

labels = [
    f"{row['seed']}\nS{row['state_id']}"
    for row in paired
]

x = np.arange(len(paired))

fig, ax = plt.subplots(figsize=(10, 4.5))

ax.plot(
    x,
    all_differences,
    marker="o",
    label="Semantic minus all three controls",
)

ax.plot(
    x,
    filtered_differences,
    marker="s",
    label="Semantic minus two controls",
)

ax.axhline(0, linewidth=1)

ax.set_xticks(x, labels)
ax.set_ylabel("Paired translation-L2 difference")
ax.set_title("Sensitivity to excluding 'ready gripping'")
ax.legend()

fig.tight_layout()

sensitivity_figure = (
    FIGURES / "06_g_control_exclusion_paired.png"
)

fig.savefig(sensitivity_figure, dpi=180)
plt.close(fig)


# ============================================================
# Terminal summary.
# ============================================================

print("=" * 76)
print("BLOCK 3 — FINAL CONTROL-EXCLUSION SENSITIVITY")
print("=" * 76)

print("\nThree-control comparison:")
print(
    json.dumps(all_summary, indent=2)
)

print("\nTwo-control comparison:")
print(
    json.dumps(filtered_summary, indent=2)
)

print("\nPer-seed comparisons:")

for seed, values in per_seed.items():
    print(f"\nSeed {seed}")

    print(
        "  All three controls:",
        values["three_control_difference"]["mean"],
    )

    print(
        "  Excluding 'ready gripping':",
        values["two_control_difference"]["mean"],
    )

print("\nOutputs:")
print(json_path)
print(csv_path)
print(translation_figure)
print(gripper_figure)
print(sensitivity_figure)

print("\nFIELD-CONTROL SENSITIVITY AUDIT: PASS")
