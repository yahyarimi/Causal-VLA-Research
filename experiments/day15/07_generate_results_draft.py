"""
September 30, Block 3: preliminary results manuscript generation.

Reconstructs descriptive historical results from saved comparison
vectors, verifies paired lexical-control sensitivity, and recomputes
real-checkpoint first-action distances.

No inference, training, simulation, or historical-file modification.
"""

import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DRAFT = ROOT / "papers/paper1/results_discussion_draft_2026-09-30.md"
METRICS = ROOT / "outputs/day15/07_results_recomputed_metrics.json"
MANIFEST = ROOT / "outputs/day15/07_results_source_manifest.json"

SOURCES = [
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
]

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

PARAPHRASE = "subtask_paraphrase_control"

G_THREE = [
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
]

G_TWO = [
    "surface_g_prepared_grasp",
    "surface_g_grasp_ready",
]

SEEDS = [20260924, 20260925, 20260926]


def check(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected, context, tol=1e-9):
    check(
        np.isclose(actual, expected, atol=tol, rtol=0),
        f"{context}: calculated={actual}, archived={expected}",
    )


def mean(values):
    values = list(values)
    check(len(values) > 0, "Cannot average an empty set")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def vector(record):
    values = np.asarray(record["action_difference"], dtype=np.float64)

    check(
        values.shape == (7,) and np.isfinite(values).all(),
        "Invalid historical action-difference vector",
    )

    return values


def first_action(record, name):
    value = np.asarray(record[name], dtype=np.float32)

    check(
        value.shape == (7,) and np.isfinite(value).all(),
        "Invalid checkpoint first-action vector",
    )

    return value.astype(np.float64)


def distance(left, right, name):
    return float(
        np.linalg.norm(
            first_action(left, name) - first_action(right, name)
        )
    )


def save_new(path, content):
    check(not path.exists(), "Output already exists: " + str(path))

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def format10(value):
    return f"{value:.10f}"


print("=" * 76)
print("SEPTEMBER 30 — BLOCK 3 RESULTS RECONSTRUCTION")
print("=" * 76)

head = subprocess.check_output(
    ["git", "rev-parse", "--short", "HEAD"],
    cwd=ROOT,
    text=True,
).strip()

check(head == "91b2e4d", "Unexpected starting Git checkpoint")

for source in SOURCES:
    check((ROOT / source).is_file(), "Missing source: " + source)

for destination in (DRAFT, METRICS, MANIFEST):
    check(
        not destination.exists(),
        "Refusing to overwrite existing output: " + str(destination),
    )

historical = read_json(SOURCES[0])
components = read_json(SOURCES[1])
sensitivity = read_json(SOURCES[2])
baseline = read_json(SOURCES[3])
zero = read_json(SOURCES[4])
preflight = read_json(SOURCES[5])
probe = read_json(SOURCES[6])
audit = read_json(SOURCES[7])

check(historical["audit_passed"] is True, "Historical audit failed")

rows = historical["comparison_rows"]

check(len(rows) == 165, "Historical comparison count differs")
check(
    historical["total_seed_state_groups"] == 15,
    "Historical state/seed-group count differs",
)

# ------------------------------------------------------------
# Independently reconstruct historical action-component metrics.
# ------------------------------------------------------------

groups = defaultdict(dict)
condition_rows = defaultdict(list)
seed_rows = defaultdict(list)

expected_names = set(SEMANTIC + SURFACE + [PARAPHRASE])

for row in rows:
    seed = int(row["seed"])
    state = int(row["state_id"])
    name = row["condition_id"]

    check(seed in SEEDS, "Unexpected noise seed")
    check(state in range(5), "Unexpected archived state")
    check(name in expected_names, "Unexpected condition")
    check(name not in groups[(seed, state)], "Duplicate comparison")

    difference = vector(row)

    computed = {
        "action_l2": float(np.linalg.norm(difference)),
        "translation_l2": float(np.linalg.norm(difference[:3])),
        "rotation_l2": float(np.linalg.norm(difference[3:6])),
        "gripper_abs_difference": abs(float(difference[6])),
        "gripper_signed_difference": float(difference[6]),
    }

    for field in (
        "action_l2",
        "translation_l2",
        "rotation_l2",
        "gripper_abs_difference",
    ):
        close(
            computed[field],
            float(row[field]),
            f"Historical vector reconstruction: {seed}/{state}/{name}/{field}",
        )

    groups[(seed, state)][name] = computed
    condition_rows[name].append(computed)
    seed_rows[seed].append((name, computed))

check(len(groups) == 15, "Expected exactly 15 state/seed groups")

for key, condition_map in groups.items():
    check(
        set(condition_map) == expected_names,
        "Missing or unexpected conditions for group " + str(key),
    )

for name in expected_names:
    check(
        len(condition_rows[name]) == 15,
        "Incorrect paired count for condition: " + name,
    )

def selected_action_mean(collection, condition_names):
    return mean(
        row["action_l2"]
        for name, row in collection
        if name in condition_names
    )


per_seed = {}

for seed in SEEDS:
    collection = seed_rows[seed]

    semantic_value = selected_action_mean(collection, SEMANTIC)
    surface_value = selected_action_mean(collection, SURFACE)
    paraphrase_value = selected_action_mean(
        collection, [PARAPHRASE]
    )

    reconstructed = {
        "semantic_mean": semantic_value,
        "matched_surface_mean": surface_value,
        "original_paraphrase_mean": paraphrase_value,
        "semantic_minus_surface": semantic_value - surface_value,
    }

    for key, value in reconstructed.items():
        close(
            value,
            historical["per_seed"][str(seed)][key],
            f"Historical per-seed metric: {seed}/{key}",
        )

    per_seed[str(seed)] = reconstructed

overall = {
    "semantic_mean": selected_action_mean(
        ((name, row) for name in expected_names
         for row in condition_rows[name]),
        SEMANTIC,
    ),
    "matched_surface_mean": selected_action_mean(
        ((name, row) for name in expected_names
         for row in condition_rows[name]),
        SURFACE,
    ),
    "original_paraphrase_mean": mean(
        item["action_l2"] for item in condition_rows[PARAPHRASE]
    ),
}

overall["semantic_minus_surface"] = (
    overall["semantic_mean"] - overall["matched_surface_mean"]
)

for key, value in overall.items():
    close(
        value,
        historical["overall"][key],
        "Historical combined metric: " + key,
    )

condition_summary = {}

for name in SEMANTIC:
    collection = condition_rows[name]

    fields = {
        "action_l2": "action_l2",
        "translation_l2": "translation_l2",
        "rotation_l2": "rotation_l2",
        "gripper_abs_difference": "gripper_abs",
    }

    reconstructed = {}

    for source_name, diagnostic_name in fields.items():
        result = mean(item[source_name] for item in collection)

        close(
            result,
            components["condition_summaries"][name][
                diagnostic_name
            ]["mean"],
            "Component diagnostic: " + name + "/" + source_name,
        )

        reconstructed[source_name] = result

    close(
        reconstructed["action_l2"],
        historical["per_condition"][name]["mean"],
        "Historical condition mean: " + name,
    )

    condition_summary[name] = reconstructed

gripper_signed = [
    item["gripper_signed_difference"]
    for item in condition_rows["gripper_intention_change"]
]

gripper_counts = {
    "positive": sum(x > 0 for x in gripper_signed),
    "negative": sum(x < 0 for x in gripper_signed),
    "zero": sum(x == 0 for x in gripper_signed),
}

check(
    gripper_counts == {
        "positive": 10,
        "negative": 4,
        "zero": 1,
    },
    "Historical gripper-command sign counts differ",
)

# ------------------------------------------------------------
# Reconstruct the expected-state lexical-control sensitivity.
# ------------------------------------------------------------

pair_archive = {
    (int(item["seed"]), int(item["state_id"])): item
    for item in sensitivity["paired_rows"]
}

check(len(pair_archive) == 15, "Incorrect sensitivity-pair count")

paired = []
per_seed_sensitivity = defaultdict(list)

for (seed, state), condition_map in sorted(groups.items()):
    semantic = condition_map["expected_state_change"]["translation_l2"]

    three = mean(
        condition_map[name]["translation_l2"]
        for name in G_THREE
    )

    two = mean(
        condition_map[name]["translation_l2"]
        for name in G_TWO
    )

    three_difference = semantic - three
    two_difference = semantic - two

    original = pair_archive[(seed, state)]

    for field, computed in (
        ("expected_state_translation_l2", semantic),
        ("three_g_controls_mean", three),
        ("two_g_controls_mean", two),
        ("semantic_minus_three_controls", three_difference),
        ("semantic_minus_two_controls", two_difference),
    ):
        close(
            computed,
            original[field],
            f"Lexical sensitivity pair {seed}/{state}/{field}",
        )

    item = {
        "seed": seed,
        "state_id": state,
        "semantic_minus_three_controls": three_difference,
        "semantic_minus_two_controls": two_difference,
    }

    paired.append(item)
    per_seed_sensitivity[str(seed)].append(item)


def sensitivity_summary(key):
    values = [row[key] for row in paired]

    return {
        "count": len(values),
        "mean": mean(values),
        "positive_count": sum(x > 0 for x in values),
        "negative_count": sum(x < 0 for x in values),
        "zero_count": sum(x == 0 for x in values),
    }


three_summary = sensitivity_summary("semantic_minus_three_controls")
two_summary = sensitivity_summary("semantic_minus_two_controls")

for archived_key, actual in (
    ("three_control_comparison", three_summary),
    ("two_control_comparison", two_summary),
):
    archived = sensitivity[archived_key]

    for key, value in actual.items():
        if key == "mean":
            close(value, archived[key], archived_key + "/" + key)
        else:
            check(
                value == archived[key],
                "Control comparison count differs: " + archived_key,
            )

sensitivity_by_seed = {}

for seed in SEEDS:
    items = per_seed_sensitivity[str(seed)]

    three_mean = mean(
        row["semantic_minus_three_controls"] for row in items
    )

    two_mean = mean(
        row["semantic_minus_two_controls"] for row in items
    )

    close(
        three_mean,
        sensitivity["per_seed"][str(seed)][
            "three_control_difference"
        ]["mean"],
        f"Three-control mean for seed {seed}",
    )

    close(
        two_mean,
        sensitivity["per_seed"][str(seed)][
            "two_control_difference"
        ]["mean"],
        f"Two-control mean for seed {seed}",
    )

    sensitivity_by_seed[str(seed)] = {
        "three_control_mean": three_mean,
        "two_control_mean": two_mean,
    }

# ------------------------------------------------------------
# Independently reconstruct real-checkpoint technical findings.
# ------------------------------------------------------------

check(
    baseline["model_inferences"] == 2
    and zero["model_inferences"] == 3
    and preflight["model_inferences"] == 0
    and probe["model_inferences"] == 6,
    "Real-checkpoint inference-count mismatch",
)

check(
    audit["full_checkpoint_first_action_inferences_recorded"] == 11,
    "Incorrect cross-block inference total",
)

check(
    zero["all_checks_passed"]
    and len(zero["checks"]) == 9
    and all(zero["checks"].values()),
    "Zero-adapter runtime checks incomplete",
)

check(
    probe["all_experimental_validity_checks_passed"]
    and len(probe["checks"]) == 11
    and all(probe["checks"].values()),
    "Fixed-probe runtime checks incomplete",
)

check(
    probe["adapter_is_trained"] is False
    and probe["semantic_equivalence_independently_validated"] is False
    and preflight["independent_semantic_validity_established"] is False,
    "Untrained-probe scientific boundary differs",
)

check(
    preflight["reasoning_ids_a"] == [0, 0, 0, 0, 0]
    and preflight["reasoning_ids_b"] == [0, 1, 0, 0, 0],
    "Synthetic probe IDs changed",
)

check(
    baseline["observation_file_sha256"]
    == zero["observation_file_sha256"]
    == probe["observation_file_sha256"],
    "Checkpoint experiments did not share an observation",
)

check(
    baseline["noise_array_sha256"]
    == zero["noise_array_sha256"]
    == probe["noise_array_sha256"],
    "Checkpoint experiments did not share archived noise",
)

check(
    baseline["checkpoint_weights_sha256"]
    == zero["checkpoint_weights_sha256"]
    == probe["checkpoint_weights_sha256"],
    "Checkpoint weights differed across comparisons",
)

check(
    preflight["adapter_parameter_sha256"]
    == probe["adapter_parameter_sha256_before"]
    == probe["adapter_parameter_sha256_after"],
    "Frozen probe parameters differ",
)

check(len(probe["records"]) == 6, "Unexpected probe record structure")

original, zero_condition, a, b, repeat, restored = probe["records"]

real_metrics = {
    "normalized_probe_activation_l2": distance(
        a, original, "normalized_first_action"
    ),
    "normalized_reasoning_id_change_l2": distance(
        b, a, "normalized_first_action"
    ),
    "postprocessed_probe_activation_l2": distance(
        a, original, "postprocessed_first_action"
    ),
    "postprocessed_reasoning_id_change_l2": distance(
        b, a, "postprocessed_first_action"
    ),
}

for key, result in real_metrics.items():
    close(
        result,
        audit["sensitivity_measurements"][key],
        "Real-checkpoint measurement: " + key,
        tol=1e-12,
    )

for field in ("normalized_first_action", "postprocessed_first_action"):
    reference = first_action(baseline["records"][0], field)

    for record in (original, zero_condition, restored):
        check(
            np.array_equal(first_action(record, field), reference),
            "Original/zero/restored action identity mismatch",
        )

    check(
        np.array_equal(
            first_action(a, field),
            first_action(repeat, field),
        ),
        "Fixed-probe exact repeat mismatch",
    )

check(
    audit["adapter_training_steps_recorded"] == 0
    and audit["simulator_actions_recorded"] == 0
    and audit["robotic_task_success_evaluated_today"] is False,
    "Incorrect real-checkpoint evaluation scope",
)

# ------------------------------------------------------------
# Write compact, independently auditable derived metrics.
# ------------------------------------------------------------

derived = {
    "schema_version": "day15_block3_recomputed_results_v1",
    "historical": {
        "state_count": 5,
        "seed_count": 3,
        "paired_groups": len(groups),
        "comparison_rows": len(rows),
        "per_seed": per_seed,
        "overall": overall,
        "semantic_condition_summaries": condition_summary,
        "gripper_signed_command_counts": gripper_counts,
        "control_sensitivity": {
            "three_controls": three_summary,
            "filtered_two_controls": two_summary,
            "per_seed": sensitivity_by_seed,
            "paired_rows": paired,
        },
    },
    "real_checkpoint": {
        "first_action_inferences": 11,
        "zero_adapter_checks": 9,
        "fixed_probe_checks": 11,
        "probe_trained": False,
        "semantic_validity_established": False,
        "measurements": real_metrics,
        "adapter_training_steps": 0,
        "simulator_actions": 0,
    },
    "additional_model_inferences": 0,
    "additional_training_steps": 0,
    "additional_simulator_actions": 0,
}

# ------------------------------------------------------------
# Create manuscript tables from reconstructed, not copied, values.
# ------------------------------------------------------------

seed_table = [
    "| Noise seed | Semantic edits | Same-length controls | "
    "Original paraphrase | Semantic minus controls |",
    "|---|---:|---:|---:|---:|",
]

for seed in SEEDS:
    item = per_seed[str(seed)]

    seed_table.append(
        f"| {seed} | {format10(item['semantic_mean'])} | "
        f"{format10(item['matched_surface_mean'])} | "
        f"{format10(item['original_paraphrase_mean'])} | "
        f"{item['semantic_minus_surface']:+.10f} |"
    )

seed_table.append(
    f"| Combined | {format10(overall['semantic_mean'])} | "
    f"{format10(overall['matched_surface_mean'])} | "
    f"{format10(overall['original_paraphrase_mean'])} | "
    f"{overall['semantic_minus_surface']:+.10f} |"
)

condition_labels = {
    "target_entity_swap": "Target-entity swap",
    "spatial_relation_reversal": "Spatial-relation reversal",
    "action_intention_reversal": "Action-intention reversal",
    "gripper_intention_change": "Gripper-intention change",
    "expected_state_change": "Expected-state change",
}

component_table = [
    "| Semantic edit | Action L2 | Translation L2 | Rotation L2 | "
    "Absolute seventh-component change |",
    "|---|---:|---:|---:|---:|",
]

for name in SEMANTIC:
    item = condition_summary[name]

    component_table.append(
        f"| {condition_labels[name]} | "
        f"{format10(item['action_l2'])} | "
        f"{format10(item['translation_l2'])} | "
        f"{format10(item['rotation_l2'])} | "
        f"{format10(item['gripper_abs_difference'])} |"
    )

sensitivity_table = [
    "| Expected-state comparison | Mean paired translation-L2 "
    "difference | Positive pairs | Negative pairs |",
    "|---|---:|---:|---:|",
    f"| All three g_t controls | "
    f"{three_summary['mean']:+.10f} | "
    f"{three_summary['positive_count']}/15 | "
    f"{three_summary['negative_count']}/15 |",
    f"| Excluding 'ready gripping' | "
    f"{two_summary['mean']:+.10f} | "
    f"{two_summary['positive_count']}/15 | "
    f"{two_summary['negative_count']}/15 |",
]

seed_sensitivity_table = [
    "| Noise seed | Three-control contrast | Filtered two-control contrast |",
    "|---|---:|---:|",
]

for seed in SEEDS:
    item = sensitivity_by_seed[str(seed)]

    seed_sensitivity_table.append(
        f"| {seed} | {item['three_control_mean']:+.10f} | "
        f"{item['two_control_mean']:+.10f} |"
    )

checkpoint_table = [
    "| Controlled comparison | Normalized first-action L2 | "
    "Postprocessed first-action L2 |",
    "|---|---:|---:|",
    "| Frozen probe A versus original baseline | "
    f"{real_metrics['normalized_probe_activation_l2']:.12f} | "
    f"{real_metrics['postprocessed_probe_activation_l2']:.12f} |",
    "| Frozen probe B versus probe A | "
    f"{real_metrics['normalized_reasoning_id_change_l2']:.12f} | "
    f"{real_metrics['postprocessed_reasoning_id_change_l2']:.12f} |",
]

draft = f"""# Paper 1 — Preliminary Results and Scientific Discussion

**Draft date:** September 30, 2026.

**Status:** Working manuscript section; descriptive preliminary evidence,
not a submitted publication or a completed learned-adapter evaluation.

## 1. Evaluation scope and separation of experimental pathways

The historical task-text diagnostic evidence covers five archived
initial states from one LIBERO task under three sampling-noise seeds.
Each of the 15 state/seed groups contains eleven factual-versus-
intervention/control comparisons, yielding 165 comparison rows.

These are repeated paired measurements, not 165 independent robot
trials or samples from a broader population of tasks.

The later September 29 experiments use one archived observation,
the original unmodified instruction, and a separately supplied
conditioning adapter in the real pretrained SmolVLA checkpoint.

The historical text-compiled and separate-adapter experiments have
different model-input interfaces. Their numerical action distances
must not be pooled.

## 2. Historical prompt-based action sensitivity

### 2.1 Semantic interventions and lexical controls

The following results were reconstructed from the saved comparison
rows' seven-dimensional first-action differences. Entries are
descriptive mean first-action Euclidean distances from the paired
factual condition.

{chr(10).join(seed_table)}

The combined semantic-minus-surface contrast is
{overall['semantic_minus_surface']:+.10f}. Its sign differs across
the three noise seeds: the semantic mean is smaller than the
same-length surface mean under seed 20260924 and larger under
seeds 20260925 and 20260926.

Thus, this experiment does not establish a stable general separation
between researcher-defined semantic edits and lexical changes.

The original subtask paraphrase has a different active token count
from the factual text (46 versus 45), so its action difference
cannot be attributed exclusively to semantics-preserving wording.

### 2.2 Intervention-specific action components

The following summaries are computed over 15 paired state/seed
measurements for each semantic condition.

{chr(10).join(component_table)}

The seven-dimensional predicted command is decomposed into the
first three translation entries, the next three rotation entries,
and the seventh command component.

These component norms are not interchangeable physical units.

The gripper-intention intervention changes the existing u_t
action-intention field rather than a sixth representation field.

Its signed seventh-component changes comprise
{gripper_counts['positive']} positive,
{gripper_counts['negative']} negative, and
{gripper_counts['zero']} exactly zero differences.

Neither the seventh-component sign nor the measured translation
difference direction was independently validated as physically
correct object-relative robot motion.

### 2.3 Sensitivity to lexical-control selection

The historical expected-state comparison uses translation L2,
contrasting the g_t semantic edit with selected g_t lexical controls.

{chr(10).join(sensitivity_table)}

The sensitivity of the comparison to control selection also
appears within each recorded noise seed:

{chr(10).join(seed_sensitivity_table)}

The phrase 'ready gripping' may denote an ongoing gripping state
rather than preserve the factual meaning 'ready grasp'.

Removing that one potentially meaning-changing control reverses
the descriptive mean contrast. This sensitivity analysis does
not independently prove semantic equivalence of the remaining
two controls.

The expected-state atomic edit may also conflict with unchanged
parts of the factual task instruction and reasoning context.

## 3. Separate pretrained-checkpoint adapter validation

### 3.1 Original-instruction baseline and zero-adapter identity

Two independent original-instruction reference predictions have
exactly matching normalized and postprocessed first actions.

The three-condition zero-adapter integration verifies the original
baseline, the zero-initialized adapter pathway, and the restored
baseline. The archived nine runtime acceptance checks passed.

The zero-adapter and restored original predictions match the
reference first action exactly in both action spaces.

These results establish baseline preservation for the tested
checkpoint pathway, not trained reasoning improvement.

### 3.2 Frozen nonzero categorical probe

The fixed nonzero adapter is deterministically initialized and
untrained. Probe A is [0, 0, 0, 0, 0], while probe B is
[0, 1, 0, 0, 0]. Only the e_t categorical slot changes.

Across six recorded real-checkpoint probe conditions, the original
baseline, zero adapter, and restored baseline agree exactly,
while the repeated probe-A action also agrees exactly.

All eleven original fixed-probe runtime experimental-validity
checks passed.

The following measurements are independently recalculated from
saved first-action vectors, separately in normalized and
postprocessed action spaces.

{chr(10).join(checkpoint_table)}

The first contrast records sensitivity to activation of the
fixed nonzero adapter. The second records sensitivity to a
single categorical input change under unchanged adapter parameters,
checkpoint, instruction, observation, preprocessing, and noise.

The probe IDs are synthetic. Their semantic equivalence and
object meanings have not been independently established.
Neither comparison demonstrates that its action difference is
physically correct or causally faithful.

### 3.3 Scope of September 29 evidence

Across the original-instruction baseline, zero-adapter integration,
and frozen-probe experiment, eleven real-checkpoint first-action
inferences were recorded.

There were zero adapter-training steps and zero simulator actions
during those experiments. Task success was not evaluated in
those experiments.

The archived cross-block audit records sixteen independent
negative-test rejections from the September 29 research blocks.
Runtime hook assertions and saved-artifact verification provide
different types of evidence and should not be conflated.

## 4. Separate simulator feasibility evidence

Earlier research recorded 25 genuine learned-policy short-horizon
simulator actions, with measurable end-effector movement in the
recorded steps. A recorded five-step rollout did not achieve
task success.

These results demonstrate execution-interface feasibility under
the recorded conditions. They are neither part of the 165 offline
historical comparisons nor part of the eleven September 29
first-action inferences, and are not a full LIBERO benchmark
success-rate evaluation.

## 5. Scientific discussion

### 5.1 Prompt sensitivity versus reasoning-action faithfulness

The historical policy responds to researcher-defined changes
in compiled reasoning text. However, same-length lexical
changes also alter its first-action outputs, and the
semantic-versus-surface ordering varies with noise seed.

The present results therefore characterize controlled action
sensitivity. They cannot establish that an action responds
to the intended meaning for the right causal reason.

### 5.2 The role of validated negative controls

The expected-state contrast changes sign when 'ready gripping'
is excluded from the lexical-control set.

This illustrates why nominally matched token counts are
insufficient evidence of matched meaning. Future controls
require independent semantic review, and their selection
must be declared before evaluating results.

The 15 paired groups reuse five observations from one task
under three noise realizations. No population-level statistical
independence or significance inference is claimed.

### 5.3 Scope of separately supplied conditioning

The actual pretrained checkpoint accepted a temporary
additive conditioning intervention without changing the
original text instruction. The zero adapter preserved the
reference action, whereas the fixed nonzero categorical
probe produced measurable controlled action sensitivity.

This establishes a technical interface for subsequent
research. It is not evidence of an adapter trained to encode
valid causal reasoning.

### 5.4 Required further experiments

The next stage requires independently reviewed annotations,
an explicit supervised objective, a frozen-backbone and
parameter-update contract, leakage-safe data splits, and
prespecified held-out evaluation.

Appropriate comparisons should include the original-instruction
baseline, text-based diagnostic controls, zero-adapter control,
and trained-adapter variants under matched observations and
sampling noise.

Geometrically validated action responses and multi-task
simulator outcomes must be evaluated separately.

## 6. Limitations and reproducibility

Historical prompt diagnostics, real-checkpoint technical tests,
and earlier short-horizon simulation remain separate forms of
evidence.

The original seed's previously audited records and the later
newly archived full-action/noise records retain their distinct
provenance. Repeating five initial states across seeds does
not create independent task samples.

The original paraphrase was not length-matched. The historical
atomic edits can introduce contextual contradictions. Lexical
control equivalence, real-world gripper-command semantics,
and physically appropriate direction responses are unresolved.

No improved trained-adapter faithfulness, held-out generalization,
or benchmark task success is claimed.

Machine-readable recomputed metrics:
`outputs/day15/07_results_recomputed_metrics.json`

Source-file fingerprint manifest:
`outputs/day15/07_results_source_manifest.json`

Historical research records and earlier manuscript versions
remain unchanged.
"""

manifest = {
    "schema_version": "day15_block3_results_source_manifest_v1",
    "date": "2026-09-30",
    "block": 3,
    "starting_commit": "91b2e4d",
    "draft_path": str(DRAFT.relative_to(ROOT)),
    "metrics_path": str(METRICS.relative_to(ROOT)),
    "source_file_sha256": {
        name: sha256(ROOT / name) for name in SOURCES
    },
    "metrics_sha256": hashlib.sha256(
        (json.dumps(derived, indent=2) + "\n").encode("utf-8")
    ).hexdigest(),
    "additional_model_inferences": 0,
    "additional_training_steps": 0,
    "additional_simulator_actions": 0,
}

metrics_text = json.dumps(derived, indent=2) + "\n"

check(
    hashlib.sha256(metrics_text.encode("utf-8")).hexdigest()
    == manifest["metrics_sha256"],
    "Derived metrics hash mismatch",
)

save_new(DRAFT, draft)
save_new(METRICS, metrics_text)
save_new(MANIFEST, json.dumps(manifest, indent=2) + "\n")

print("Evidence source files fingerprinted:", len(SOURCES))
print("Historical action vectors checked:", len(rows))
print("Historical state/seed groups checked:", len(groups))
print("Lexical-control sensitivity pairs checked:", len(paired))
print("Semantic-minus-surface combined:",
      format10(overall["semantic_minus_surface"]))
print("Three-control expected-state contrast:",
      format10(three_summary["mean"]))
print("Filtered two-control contrast:",
      format10(two_summary["mean"]))
print("Real-checkpoint first-action measurements recalculated: 4/4")
print("Additional inference/training/simulator actions: 0")
print("Draft:", DRAFT.relative_to(ROOT))
print("Metrics:", METRICS.relative_to(ROOT))
print("Manifest:", MANIFEST.relative_to(ROOT))
print("SEPTEMBER 30 BLOCK 3 RESULTS GENERATION: PASS")
