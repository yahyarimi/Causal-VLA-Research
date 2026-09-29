"""
September 30 — Block 3 independent results verification.

Recomputes descriptive measurements from historical action-difference
vectors and real-checkpoint first-action vectors. Checks provenance,
written tables, and scientific boundaries.

Negative tests alter in-memory copies only.
No model inference, training, simulation, or source modification.
"""

import copy
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DRAFT_PATH = ROOT / "papers/paper1/results_discussion_draft_2026-09-30.md"
METRICS_PATH = ROOT / "outputs/day15/07_results_recomputed_metrics.json"
MANIFEST_PATH = ROOT / "outputs/day15/07_results_source_manifest.json"

EXPECTED_SOURCES = {
    "outputs/day12/03_multiseed_verified_aggregate.json",
    "outputs/day12/04_field_component_diagnostics.json",
    "outputs/day12/06_field_control_sensitivity.json",
    "outputs/day14/01_real_checkpoint_baseline.json",
    "outputs/day14/03_zero_adapter_real_integration.json",
    "outputs/day14/05_fixed_probe_adapter_preflight.json",
    "outputs/day14/06_real_fixed_probe_inference.json",
    "outputs/day14/08_crossblock_evidence_audit.json",
    "papers/paper1/preliminary_methods_results_2026-09-27.md",
    "papers/paper1/real_checkpoint_adapter_addendum_2026-09-29.md",
    "papers/paper1/methodology_draft_2026-09-30.md",
    "papers/paper1/manuscript_blueprint_2026-09-30.md",
}

SEMANTIC = (
    "target_entity_swap",
    "spatial_relation_reversal",
    "action_intention_reversal",
    "gripper_intention_change",
    "expected_state_change",
)

SURFACE = (
    "surface_q_advance",
    "surface_u_advance_gripper_open",
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
)

PARAPHRASE = "subtask_paraphrase_control"

G_ALL = (
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
)

G_FILTERED = (
    "surface_g_prepared_grasp",
    "surface_g_grasp_ready",
)

SEEDS = (20260924, 20260925, 20260926)

LABELS = {
    "target_entity_swap": "Target-entity swap",
    "spatial_relation_reversal": "Spatial-relation reversal",
    "action_intention_reversal": "Action-intention reversal",
    "gripper_intention_change": "Gripper-intention change",
    "expected_state_change": "Expected-state change",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_close(actual, expected, label, tolerance=1e-9):
    require(
        math.isclose(
            float(actual),
            float(expected),
            rel_tol=0.0,
            abs_tol=tolerance,
        ),
        f"{label}: calculated={actual}; recorded={expected}",
    )


def average(values):
    materialized = list(values)

    require(len(materialized) > 0, "Empty numerical comparison")

    return float(
        np.mean(np.asarray(materialized, dtype=np.float64))
    )


def action_difference(record):
    value = np.asarray(
        record["action_difference"],
        dtype=np.float64,
    )

    require(
        value.shape == (7,) and np.isfinite(value).all(),
        "Invalid historical seven-dimensional action difference",
    )

    return value


def checkpoint_action(record, field):
    value = np.asarray(record[field], dtype=np.float32)

    require(
        value.shape == (7,) and np.isfinite(value).all(),
        "Invalid real-checkpoint action vector",
    )

    return value.astype(np.float64)


def checkpoint_distance(left, right, field):
    return float(
        np.linalg.norm(
            checkpoint_action(left, field)
            - checkpoint_action(right, field)
        )
    )


def formatting(value):
    return f"{value:.10f}"


def compact(value):
    return " ".join(value.split())


def replace_whitespace_aware(text, old, new):
    pattern = r"\s+".join(
        re.escape(part) for part in old.split()
    )

    matches = list(re.finditer(pattern, text))

    require(
        len(matches) == 1,
        "Negative-test target missing or duplicated: " + old,
    )

    match = matches[0]

    return text[:match.start()] + new + text[match.end():]


historical = read_json(
    "outputs/day12/03_multiseed_verified_aggregate.json"
)

components = read_json(
    "outputs/day12/04_field_component_diagnostics.json"
)

sensitivity = read_json(
    "outputs/day12/06_field_control_sensitivity.json"
)

baseline = read_json(
    "outputs/day14/01_real_checkpoint_baseline.json"
)

zero = read_json(
    "outputs/day14/03_zero_adapter_real_integration.json"
)

preflight = read_json(
    "outputs/day14/05_fixed_probe_adapter_preflight.json"
)

probe = read_json(
    "outputs/day14/06_real_fixed_probe_inference.json"
)

audit = read_json(
    "outputs/day14/08_crossblock_evidence_audit.json"
)

manifest = json.loads(
    MANIFEST_PATH.read_text(encoding="utf-8")
)

derived = json.loads(
    METRICS_PATH.read_text(encoding="utf-8")
)

draft = DRAFT_PATH.read_text(encoding="utf-8")


# ------------------------------------------------------------
# Independently compute expected values from ORIGINAL records.
# ------------------------------------------------------------

raw_rows = historical["comparison_rows"]

require(len(raw_rows) == 165, "Original comparison count mismatch")
require(historical["audit_passed"] is True, "Historical audit failed")

groups = defaultdict(dict)
by_condition = defaultdict(list)
by_seed = defaultdict(list)

expected_conditions = set(SEMANTIC + SURFACE + (PARAPHRASE,))

for row in raw_rows:
    seed = int(row["seed"])
    state = int(row["state_id"])
    name = row["condition_id"]

    require(seed in SEEDS, "Unexpected archived noise seed")
    require(state in range(5), "Unexpected state identifier")
    require(name in expected_conditions, "Unexpected condition")
    require(
        name not in groups[(seed, state)],
        "Duplicate historical condition within state/seed group",
    )

    delta = action_difference(row)

    result = {
        "action_l2": float(np.linalg.norm(delta)),
        "translation_l2": float(np.linalg.norm(delta[:3])),
        "rotation_l2": float(np.linalg.norm(delta[3:6])),
        "gripper_abs_difference": abs(float(delta[6])),
        "gripper_signed_difference": float(delta[6]),
    }

    for key in (
        "action_l2",
        "translation_l2",
        "rotation_l2",
        "gripper_abs_difference",
    ):
        assert_close(
            result[key],
            row[key],
            f"Original historical row {seed}/{state}/{name}/{key}",
        )

    groups[(seed, state)][name] = result
    by_condition[name].append(result)
    by_seed[seed].append((name, result))

require(len(groups) == 15, "Original state/seed group count mismatch")

for key, conditions in groups.items():
    require(
        set(conditions) == expected_conditions,
        "Incomplete condition set: " + str(key),
    )

for name in expected_conditions:
    require(
        len(by_condition[name]) == 15,
        "Incorrect original per-condition denominator: " + name,
    )


def condition_mean(name, key):
    return average(item[key] for item in by_condition[name])


def family_mean(seed, family):
    return average(
        result["action_l2"]
        for name, result in by_seed[seed]
        if name in family
    )


expected_seed = {}

for seed in SEEDS:
    semantic = family_mean(seed, SEMANTIC)
    surface = family_mean(seed, SURFACE)
    paraphrase = family_mean(seed, (PARAPHRASE,))

    expected_seed[str(seed)] = {
        "semantic_mean": semantic,
        "matched_surface_mean": surface,
        "original_paraphrase_mean": paraphrase,
        "semantic_minus_surface": semantic - surface,
    }

expected_overall = {
    "semantic_mean": average(
        condition_mean(name, "action_l2") for name in SEMANTIC
    ),
    "matched_surface_mean": average(
        condition_mean(name, "action_l2") for name in SURFACE
    ),
    "original_paraphrase_mean": condition_mean(
        PARAPHRASE, "action_l2"
    ),
}

expected_overall["semantic_minus_surface"] = (
    expected_overall["semantic_mean"]
    - expected_overall["matched_surface_mean"]
)

expected_conditions_metrics = {}

for name in SEMANTIC:
    expected_conditions_metrics[name] = {
        key: condition_mean(name, key)
        for key in (
            "action_l2",
            "translation_l2",
            "rotation_l2",
            "gripper_abs_difference",
        )
    }

signed_gripper = [
    item["gripper_signed_difference"]
    for item in by_condition["gripper_intention_change"]
]

expected_gripper = {
    "positive": sum(value > 0 for value in signed_gripper),
    "negative": sum(value < 0 for value in signed_gripper),
    "zero": sum(value == 0 for value in signed_gripper),
}

require(
    expected_gripper == {
        "positive": 10,
        "negative": 4,
        "zero": 1,
    },
    "Original gripper-sign counts inconsistent",
)

expected_pairs = {}

for (seed, state), conditions in sorted(groups.items()):
    expected_state = conditions[
        "expected_state_change"
    ]["translation_l2"]

    all_controls = average(
        conditions[name]["translation_l2"] for name in G_ALL
    )

    filtered_controls = average(
        conditions[name]["translation_l2"] for name in G_FILTERED
    )

    expected_pairs[(seed, state)] = {
        "seed": seed,
        "state_id": state,
        "semantic_minus_three_controls":
            expected_state - all_controls,
        "semantic_minus_two_controls":
            expected_state - filtered_controls,
    }


def summarize_pairs(name):
    values = [row[name] for row in expected_pairs.values()]

    return {
        "count": len(values),
        "mean": average(values),
        "positive_count": sum(value > 0 for value in values),
        "negative_count": sum(value < 0 for value in values),
        "zero_count": sum(value == 0 for value in values),
    }


expected_three = summarize_pairs("semantic_minus_three_controls")
expected_two = summarize_pairs("semantic_minus_two_controls")

expected_sensitivity_seed = {}

for seed in SEEDS:
    subset = [
        item for (s, _), item in expected_pairs.items()
        if s == seed
    ]

    expected_sensitivity_seed[str(seed)] = {
        "three_control_mean": average(
            item["semantic_minus_three_controls"] for item in subset
        ),
        "two_control_mean": average(
            item["semantic_minus_two_controls"] for item in subset
        ),
    }

require(len(probe["records"]) == 6, "Original probe record count differs")

original, zero_action, probe_a, probe_b, repeated_a, restored = (
    probe["records"]
)

expected_checkpoint = {
    "normalized_probe_activation_l2": checkpoint_distance(
        probe_a, original, "normalized_first_action"
    ),
    "normalized_reasoning_id_change_l2": checkpoint_distance(
        probe_b, probe_a, "normalized_first_action"
    ),
    "postprocessed_probe_activation_l2": checkpoint_distance(
        probe_a, original, "postprocessed_first_action"
    ),
    "postprocessed_reasoning_id_change_l2": checkpoint_distance(
        probe_b, probe_a, "postprocessed_first_action"
    ),
}


def validate(candidate_manifest, candidate_metrics, candidate_draft):

    # A. Provenance and source integrity

    require(
        candidate_manifest["schema_version"]
        == "day15_block3_results_source_manifest_v1",
        "Incorrect results-manifest schema",
    )

    require(
        candidate_manifest["date"] == "2026-09-30"
        and candidate_manifest["block"] == 3
        and candidate_manifest["starting_commit"] == "91b2e4d",
        "Incorrect research checkpoint provenance",
    )

    require(
        candidate_manifest["draft_path"]
        == "papers/paper1/results_discussion_draft_2026-09-30.md",
        "Incorrect manuscript path",
    )

    require(
        candidate_manifest["metrics_path"]
        == "outputs/day15/07_results_recomputed_metrics.json",
        "Incorrect derived-metrics path",
    )

    fingerprints = candidate_manifest["source_file_sha256"]

    require(
        set(fingerprints) == EXPECTED_SOURCES,
        "Unexpected or missing source files",
    )

    for name, expected_hash in fingerprints.items():
        require(
            fingerprint(ROOT / name) == expected_hash,
            "Source fingerprint mismatch: " + name,
        )

    # B. Independent numerical reconstruction

    require(
        candidate_metrics["schema_version"]
        == "day15_block3_recomputed_results_v1",
        "Incorrect derived-metrics schema",
    )

    h = candidate_metrics["historical"]

    require(
        (
            h["state_count"],
            h["seed_count"],
            h["paired_groups"],
            h["comparison_rows"],
        ) == (5, 3, 15, 165),
        "Incorrect historical experimental scope",
    )

    require(
        set(h["per_seed"]) == {str(seed) for seed in SEEDS},
        "Incomplete per-seed results",
    )

    for seed in SEEDS:
        for name, expected in expected_seed[str(seed)].items():
            assert_close(
                h["per_seed"][str(seed)][name],
                expected,
                f"Derived per-seed result {seed}/{name}",
            )

            assert_close(
                historical["per_seed"][str(seed)][name],
                expected,
                f"Original per-seed result {seed}/{name}",
            )

    for name, expected in expected_overall.items():
        assert_close(
            h["overall"][name],
            expected,
            "Derived combined result: " + name,
        )

        assert_close(
            historical["overall"][name],
            expected,
            "Original combined result: " + name,
        )

    require(
        set(h["semantic_condition_summaries"]) == set(SEMANTIC),
        "Incomplete semantic intervention summaries",
    )

    component_archive_keys = {
        "action_l2": "action_l2",
        "translation_l2": "translation_l2",
        "rotation_l2": "rotation_l2",
        "gripper_abs_difference": "gripper_abs",
    }

    for name in SEMANTIC:
        for metric, expected in expected_conditions_metrics[name].items():
            assert_close(
                h["semantic_condition_summaries"][name][metric],
                expected,
                f"Derived component result: {name}/{metric}",
            )

            assert_close(
                components["condition_summaries"][name][
                    component_archive_keys[metric]
                ]["mean"],
                expected,
                f"Original component result: {name}/{metric}",
            )

    require(
        h["gripper_signed_command_counts"] == expected_gripper,
        "Incorrect signed seventh-component counts",
    )

    # C. Lexical-control selection sensitivity

    control = h["control_sensitivity"]

    require(
        len(control["paired_rows"]) == 15,
        "Derived control-sensitivity pair count differs",
    )

    actual_pair_map = {
        (int(row["seed"]), int(row["state_id"])): row
        for row in control["paired_rows"]
    }

    source_pair_map = {
        (int(row["seed"]), int(row["state_id"])): row
        for row in sensitivity["paired_rows"]
    }

    require(
        set(actual_pair_map) == set(expected_pairs)
        == set(source_pair_map),
        "Missing or duplicated control-sensitivity pairing",
    )

    for key, expected in expected_pairs.items():
        for field in (
            "semantic_minus_three_controls",
            "semantic_minus_two_controls",
        ):
            assert_close(
                actual_pair_map[key][field],
                expected[field],
                f"Derived paired-control contrast {key}/{field}",
            )

            assert_close(
                source_pair_map[key][field],
                expected[field],
                f"Original paired-control contrast {key}/{field}",
            )

    for derived_key, archived_key, expected in (
        (
            "three_controls",
            "three_control_comparison",
            expected_three,
        ),
        (
            "filtered_two_controls",
            "two_control_comparison",
            expected_two,
        ),
    ):
        for field, value in expected.items():
            actual = control[derived_key][field]
            original_value = sensitivity[archived_key][field]

            if field == "mean":
                assert_close(
                    actual, value,
                    f"Derived {derived_key}/{field}",
                )

                assert_close(
                    original_value, value,
                    f"Original {archived_key}/{field}",
                )
            else:
                require(
                    actual == value and original_value == value,
                    f"Incorrect {derived_key}/{field}",
                )

    require(
        set(control["per_seed"]) == set(expected_sensitivity_seed),
        "Incomplete per-seed control analysis",
    )

    for seed in SEEDS:
        key = str(seed)
        expected = expected_sensitivity_seed[key]

        for metric, value in expected.items():
            assert_close(
                control["per_seed"][key][metric],
                value,
                f"Derived control sensitivity {seed}/{metric}",
            )

        assert_close(
            sensitivity["per_seed"][key][
                "three_control_difference"
            ]["mean"],
            expected["three_control_mean"],
            f"Original three-control contrast {seed}",
        )

        assert_close(
            sensitivity["per_seed"][key][
                "two_control_difference"
            ]["mean"],
            expected["two_control_mean"],
            f"Original two-control contrast {seed}",
        )

    # D. Real checkpoint and first-action measurements

    real = candidate_metrics["real_checkpoint"]

    require(
        real["first_action_inferences"] == 11
        == audit["full_checkpoint_first_action_inferences_recorded"],
        "Incorrect pretrained-checkpoint inference count",
    )

    require(
        baseline["model_inferences"]
        + zero["model_inferences"]
        + preflight["model_inferences"]
        + probe["model_inferences"]
        == 11,
        "Original block inference totals differ",
    )

    require(
        real["zero_adapter_checks"] == 9
        and zero["all_checks_passed"] is True
        and len(zero["checks"]) == 9
        and all(zero["checks"].values()),
        "Zero-adapter validity checks incomplete",
    )

    require(
        real["fixed_probe_checks"] == 11
        and probe["all_experimental_validity_checks_passed"] is True
        and len(probe["checks"]) == 11
        and all(probe["checks"].values()),
        "Frozen-probe validity checks incomplete",
    )

    require(
        real["probe_trained"] is False
        and real["semantic_validity_established"] is False
        and probe["adapter_is_trained"] is False
        and probe["semantic_equivalence_independently_validated"] is False,
        "Probe training or semantic-validity boundary overstated",
    )

    require(
        baseline["observation_file_sha256"]
        == zero["observation_file_sha256"]
        == probe["observation_file_sha256"],
        "Pretrained-checkpoint observation identity mismatch",
    )

    require(
        baseline["noise_array_sha256"]
        == zero["noise_array_sha256"]
        == probe["noise_array_sha256"],
        "Pretrained-checkpoint noise identity mismatch",
    )

    require(
        baseline["checkpoint_weights_sha256"]
        == zero["checkpoint_weights_sha256"]
        == probe["checkpoint_weights_sha256"],
        "Pretrained-checkpoint weight identity mismatch",
    )

    require(
        preflight["adapter_parameter_sha256"]
        == probe["adapter_parameter_sha256_before"]
        == probe["adapter_parameter_sha256_after"],
        "Frozen probe parameters changed",
    )

    for space in (
        "normalized_first_action",
        "postprocessed_first_action",
    ):
        reference = checkpoint_action(
            baseline["records"][0], space
        )

        for record in (original, zero_action, restored):
            require(
                np.array_equal(
                    checkpoint_action(record, space), reference
                ),
                "Baseline or restored prediction mismatch",
            )

        require(
            np.array_equal(
                checkpoint_action(probe_a, space),
                checkpoint_action(repeated_a, space),
            ),
            "Frozen-probe repeat mismatch",
        )

    require(
        set(real["measurements"]) == set(expected_checkpoint),
        "Incomplete checkpoint sensitivity measurements",
    )

    for name, expected in expected_checkpoint.items():
        assert_close(
            real["measurements"][name],
            expected,
            "Derived checkpoint measurement: " + name,
            tolerance=1e-12,
        )

        assert_close(
            audit["sensitivity_measurements"][name],
            expected,
            "Original checkpoint measurement: " + name,
            tolerance=1e-12,
        )

    require(
        real["adapter_training_steps"] == 0
        and real["simulator_actions"] == 0
        and audit["adapter_training_steps_recorded"] == 0
        and audit["simulator_actions_recorded"] == 0,
        "Unsupported training or simulator execution claim",
    )

    require(
        candidate_metrics["additional_model_inferences"] == 0
        and candidate_metrics["additional_training_steps"] == 0
        and candidate_metrics["additional_simulator_actions"] == 0,
        "Block 3 incorrectly reports additional execution",
    )

    require(
        candidate_manifest["additional_model_inferences"] == 0
        and candidate_manifest["additional_training_steps"] == 0
        and candidate_manifest["additional_simulator_actions"] == 0,
        "Source manifest incorrectly reports additional execution",
    )

    # E. Independently check tables in the written manuscript

    headings = (
        "## 1. Evaluation scope and separation of experimental pathways",
        "## 2. Historical prompt-based action sensitivity",
        "### 2.1 Semantic interventions and lexical controls",
        "### 2.2 Intervention-specific action components",
        "### 2.3 Sensitivity to lexical-control selection",
        "## 3. Separate pretrained-checkpoint adapter validation",
        "### 3.1 Original-instruction baseline and zero-adapter identity",
        "### 3.2 Frozen nonzero categorical probe",
        "### 3.3 Scope of September 29 evidence",
        "## 4. Separate simulator feasibility evidence",
        "## 5. Scientific discussion",
        "### 5.1 Prompt sensitivity versus reasoning-action faithfulness",
        "### 5.2 The role of validated negative controls",
        "### 5.3 Scope of separately supplied conditioning",
        "### 5.4 Required further experiments",
        "## 6. Limitations and reproducibility",
    )

    for heading in headings:
        require(
            candidate_draft.count(heading) == 1,
            "Missing or duplicated results heading: " + heading,
        )

    for seed in SEEDS:
        item = expected_seed[str(seed)]

        expected_row = (
            f"| {seed} | {formatting(item['semantic_mean'])} | "
            f"{formatting(item['matched_surface_mean'])} | "
            f"{formatting(item['original_paraphrase_mean'])} | "
            f"{item['semantic_minus_surface']:+.10f} |"
        )

        require(
            candidate_draft.count(expected_row) == 1,
            "Incorrect per-seed manuscript row: " + str(seed),
        )

    combined = (
        f"| Combined | "
        f"{formatting(expected_overall['semantic_mean'])} | "
        f"{formatting(expected_overall['matched_surface_mean'])} | "
        f"{formatting(expected_overall['original_paraphrase_mean'])} | "
        f"{expected_overall['semantic_minus_surface']:+.10f} |"
    )

    require(
        candidate_draft.count(combined) == 1,
        "Incorrect combined manuscript result",
    )

    for name, item in expected_conditions_metrics.items():
        expected_row = (
            f"| {LABELS[name]} | "
            f"{formatting(item['action_l2'])} | "
            f"{formatting(item['translation_l2'])} | "
            f"{formatting(item['rotation_l2'])} | "
            f"{formatting(item['gripper_abs_difference'])} |"
        )

        require(
            candidate_draft.count(expected_row) == 1,
            "Incorrect component table row: " + name,
        )

    expected_control_rows = (
        (
            f"| All three g_t controls | "
            f"{expected_three['mean']:+.10f} | "
            f"{expected_three['positive_count']}/15 | "
            f"{expected_three['negative_count']}/15 |"
        ),
        (
            f"| Excluding 'ready gripping' | "
            f"{expected_two['mean']:+.10f} | "
            f"{expected_two['positive_count']}/15 | "
            f"{expected_two['negative_count']}/15 |"
        ),
    )

    for row in expected_control_rows:
        require(
            candidate_draft.count(row) == 1,
            "Incorrect lexical-control sensitivity table",
        )

    for seed in SEEDS:
        item = expected_sensitivity_seed[str(seed)]

        expected_row = (
            f"| {seed} | "
            f"{item['three_control_mean']:+.10f} | "
            f"{item['two_control_mean']:+.10f} |"
        )

        require(
            candidate_draft.count(expected_row) == 1,
            "Incorrect per-seed sensitivity table",
        )

    checkpoint_rows = (
        (
            "| Frozen probe A versus original baseline | "
            f"{expected_checkpoint['normalized_probe_activation_l2']:.12f} | "
            f"{expected_checkpoint['postprocessed_probe_activation_l2']:.12f} |"
        ),
        (
            "| Frozen probe B versus probe A | "
            f"{expected_checkpoint['normalized_reasoning_id_change_l2']:.12f} | "
            f"{expected_checkpoint['postprocessed_reasoning_id_change_l2']:.12f} |"
        ),
    )

    for row in checkpoint_rows:
        require(
            candidate_draft.count(row) == 1,
            "Incorrect real-checkpoint manuscript measurement",
        )

    # F. Scientific interpretation must not be lost during editing.

    document = compact(candidate_draft)

    essential_boundaries = (
        "These are repeated paired measurements, not 165 "
        "independent robot trials or samples from a broader "
        "population of tasks.",
        "Their numerical action distances must not be pooled.",
        "Thus, this experiment does not establish a stable "
        "general separation between researcher-defined semantic "
        "edits and lexical changes.",
        "This sensitivity analysis does not independently prove "
        "semantic equivalence of the remaining two controls.",
        "The fixed nonzero adapter is deterministically initialized "
        "and untrained.",
        "The probe IDs are synthetic.",
        "Neither comparison demonstrates that its action difference "
        "is physically correct or causally faithful.",
        "There were zero adapter-training steps and zero simulator "
        "actions during those experiments.",
        "They are neither part of the 165 offline historical "
        "comparisons nor part of the eleven September 29 "
        "first-action inferences",
        "No population-level statistical independence or "
        "significance inference is claimed.",
        "No improved trained-adapter faithfulness, held-out "
        "generalization, or benchmark task success is claimed.",
        "Historical research records and earlier manuscript "
        "versions remain unchanged.",
    )

    for statement in essential_boundaries:
        require(
            statement in document,
            "Missing scientific interpretation boundary: " + statement,
        )

    # Verify that the committed source/metrics digest contract
    # describes the on-disk derived output.
    require(
        candidate_manifest["metrics_sha256"]
        == fingerprint(METRICS_PATH),
        "Derived metrics file fingerprint mismatch",
    )


def expect_rejection(label, candidate_manifest, candidate_metrics,
                     candidate_draft):
    try:
        validate(
            candidate_manifest,
            candidate_metrics,
            candidate_draft,
        )
    except ValueError as error:
        print(f"PASS rejected {label}: {error}")
        return

    raise AssertionError(
        "Deliberately invalid result accepted: " + label
    )


print("=" * 76)
print("SEPTEMBER 30 — INDEPENDENT BLOCK 3 RESULTS VERIFICATION")
print("=" * 76)

validate(manifest, derived, draft)

print("PASS: all 12 source-file fingerprints")
print("PASS: all 165 historical action vectors and 15 paired groups")
print("PASS: combined and per-seed descriptive measurements")
print("PASS: all five semantic action-component summaries")
print("PASS: gripper-command sign counts")
print("PASS: 15 reconstructed lexical-control sensitivity pairs")
print("PASS: four recalculated real-checkpoint first-action measurements")
print("PASS: manuscript tables and scientific interpretation boundaries")

# Fourteen deliberately invalid in-memory artifacts.

bad_manifest = copy.deepcopy(manifest)
name = sorted(bad_manifest["source_file_sha256"])[0]
bad_manifest["source_file_sha256"][name] = "0" * 64

expect_rejection(
    "corrupted source fingerprint", bad_manifest, derived, draft
)

bad = copy.deepcopy(derived)
bad["historical"]["comparison_rows"] = 166

expect_rejection(
    "invented historical comparison", manifest, bad, draft
)

bad = copy.deepcopy(derived)
bad["historical"]["control_sensitivity"]["paired_rows"].pop()

expect_rejection(
    "missing sensitivity pair", manifest, bad, draft
)

bad = copy.deepcopy(derived)
bad["historical"]["per_seed"]["20260924"][
    "semantic_mean"
] += 0.02

expect_rejection(
    "altered per-seed result", manifest, bad, draft
)

bad = copy.deepcopy(derived)
bad["historical"]["gripper_signed_command_counts"][
    "positive"
] = 15

expect_rejection(
    "fabricated gripper-command consistency", manifest, bad, draft
)

bad = copy.deepcopy(derived)
bad["historical"]["control_sensitivity"]["three_controls"][
    "mean"
] = abs(expected_three["mean"])

expect_rejection(
    "reversed original lexical-control contrast", manifest, bad, draft
)

bad = copy.deepcopy(derived)
bad["historical"]["control_sensitivity"]["paired_rows"][0][
    "semantic_minus_two_controls"
] += 0.1

expect_rejection(
    "corrupted individual sensitivity pair", manifest, bad, draft
)

bad = copy.deepcopy(derived)
bad["real_checkpoint"]["measurements"][
    "normalized_reasoning_id_change_l2"
] += 0.1

expect_rejection(
    "altered checkpoint measurement", manifest, bad, draft
)

bad = copy.deepcopy(derived)
bad["real_checkpoint"]["probe_trained"] = True

expect_rejection(
    "fabricated trained-adapter claim", manifest, bad, draft
)

bad = copy.deepcopy(derived)
bad["real_checkpoint"]["simulator_actions"] = 25

expect_rejection(
    "misattributed historical simulator actions", manifest, bad, draft
)

expected_combined_row = (
    f"| Combined | "
    f"{formatting(expected_overall['semantic_mean'])} | "
    f"{formatting(expected_overall['matched_surface_mean'])} | "
    f"{formatting(expected_overall['original_paraphrase_mean'])} | "
    f"{expected_overall['semantic_minus_surface']:+.10f} |"
)

require(
    draft.count(expected_combined_row) == 1,
    "Original combined table row missing or duplicated",
)

wrong = draft.replace(
    expected_combined_row,
    "| Combined | 0.0000000000 | 0.0000000000 | "
    "0.0000000000 | +0.0000000000 |",
    1,
)

require(wrong != draft, "Negative numerical-table edit failed")

expect_rejection(
    "altered written aggregate table", manifest, derived, wrong
)

wrong = replace_whitespace_aware(
    draft,
    "Their numerical action distances must not be pooled.",
    "Their numerical action distances can be pooled.",
)

expect_rejection(
    "merged experimental interfaces", manifest, derived, wrong
)

wrong = replace_whitespace_aware(
    draft,
    "No improved trained-adapter faithfulness, held-out "
    "generalization, or benchmark task success is claimed.",
    "Improved trained-adapter faithfulness and task success are proven.",
)

expect_rejection(
    "unsupported learned-policy improvement", manifest, derived, wrong
)

bad_manifest = copy.deepcopy(manifest)
bad_manifest["metrics_sha256"] = "0" * 64

expect_rejection(
    "corrupted derived-metrics fingerprint",
    bad_manifest,
    derived,
    draft,
)

print()
print("Source-file fingerprints: 12/12 PASS")
print("Historical comparison vectors: 165/165 PASS")
print("Lexical-control paired groups: 15/15 PASS")
print("Real-checkpoint action metrics: 4/4 PASS")
print("Independent negative tests: 14/14 PASS")
print("Additional model inference: 0")
print("Additional adapter training: 0")
print("Additional simulator actions: 0")
print("SEPTEMBER 30 BLOCK 3 INDEPENDENT VERIFICATION: PASS")
