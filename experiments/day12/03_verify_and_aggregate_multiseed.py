"""
September 27 — Block 2, Stage 5.

Independently verify ten newly archived state/seed groups
and aggregate them with the previously audited seed 20260924.

No model or simulator execution.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DAY10 = ROOT / "outputs/day10/multistate_observations"
DAY11 = ROOT / "outputs/day11"
DAY12 = ROOT / "outputs/day12"

SEEDS = [20260924, 20260925, 20260926]
NEW_SEEDS = SEEDS[1:]
STATES = range(5)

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
FACTUAL = "factual_reasoning"
REPEAT = "factual_reasoning_repeat"

COMPARISON_IDS = SEMANTIC + [ORIGINAL] + SURFACE
ALL_IDS = set(COMPARISON_IDS + [FACTUAL, REPEAT])


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(value):
    array = np.ascontiguousarray(value)

    return hashlib.sha256(array.tobytes()).hexdigest()


def action(value):
    result = np.asarray(value, dtype=np.float32)

    assert result.shape == (7,), result.shape
    assert np.isfinite(result).all()

    return result


def difference_metrics(reference, candidate):
    diff = (
        action(candidate).astype(np.float64)
        - action(reference).astype(np.float64)
    )

    return {
        "action_l2": float(np.linalg.norm(diff)),
        "translation_l2": float(np.linalg.norm(diff[:3])),
        "rotation_l2": float(np.linalg.norm(diff[3:6])),
        "gripper_abs_difference": float(abs(diff[6])),
        "action_difference": diff.tolist(),
    }


def assert_close(a, b, label):
    assert np.isclose(
        float(a),
        float(b),
        rtol=0,
        atol=1e-9,
    ), f"{label}: {a} != {b}"


block3 = load(
    DAY11 / "multistate_reasoning_sensitivity.json"
)

block4 = load(
    DAY11 / "multistate_matched_surface_controls.json"
)

previous_audit = load(
    DAY12 / "01_archived_evidence_audit.json"
)

assert previous_audit["audit_passed"]
assert previous_audit["num_failed"] == 0

old_actions = {
    (int(r["state_id"]), r["condition_id"]): action(r["action"])
    for r in block3["records"]
}

old_surface = {
    (
        int(state["state_id"]),
        control["condition_id"],
    ): action(control["action"])

    for state in block4["state_results"]
    for control in state["surface_controls"]
}

reference_states = {
    int(item["state_id"]): item
    for item in block3["state_summaries"]
}

observations = {}

for state in STATES:
    path = DAY10 / f"task_00_state_{state:02d}.npz"

    with np.load(path, allow_pickle=False) as archive:
        observations[state] = {
            "agentview": fingerprint(archive["agentview_image"]),
            "wrist": fingerprint(archive["wrist_image"]),
            "position": fingerprint(archive["eef_position"]),
            "quaternion": fingerprint(archive["eef_quaternion"]),
            "gripper": fingerprint(archive["gripper_qpos"]),
        }

    assert (
        observations[state]["agentview"]
        == reference_states[state]["agentview_sha256"]
    )

    assert (
        observations[state]["wrist"]
        == reference_states[state]["wrist_sha256"]
    )


print("=" * 76)
print("SEPTEMBER 27 — INDEPENDENT MULTI-SEED VERIFICATION")
print("=" * 76)

rows = []
token_reference = {}
text_reference = {}
noise_hashes = {
    20260924: block3["noise_sha256"]
}

new_groups_verified = 0
new_records_verified = 0
new_comparisons_verified = 0
new_repeats_verified = 0


def add_comparisons(seed, state, factual, alternatives, source):
    for condition_id in COMPARISON_IDS:
        metric = difference_metrics(
            factual,
            alternatives[condition_id],
        )

        kind = (
            "semantic"
            if condition_id in SEMANTIC
            else "original_paraphrase"
            if condition_id == ORIGINAL
            else "matched_surface"
        )

        rows.append({
            "seed": seed,
            "state_id": state,
            "condition_id": condition_id,
            "kind": kind,
            "source": source,
            **metric,
        })


# ============================================================
# Previous seed: combine independently audited Blocks 3 and 4.
# ============================================================

for state in STATES:
    factual = old_actions[(state, FACTUAL)]
    repeat = old_actions[(state, REPEAT)]

    assert np.array_equal(factual, repeat)

    alternatives = {}

    for condition_id in SEMANTIC + [ORIGINAL]:
        alternatives[condition_id] = old_actions[
            (state, condition_id)
        ]

    for condition_id in SURFACE:
        alternatives[condition_id] = old_surface[
            (state, condition_id)
        ]

    add_comparisons(
        20260924,
        state,
        factual,
        alternatives,
        "previously_independently_audited_block3_block4",
    )


# ============================================================
# New seeds: verify complete saved data independently.
# ============================================================

for seed in NEW_SEEDS:
    noise_path = DAY12 / f"noise_seed_{seed}.npy"

    noise = np.load(noise_path, allow_pickle=False)

    assert noise.shape == (1, 50, 32)
    assert noise.dtype == np.float32
    assert np.isfinite(noise).all()

    noise_hash = fingerprint(noise)
    noise_hashes[seed] = noise_hash

    print(f"\nSeed {seed}")
    print("Noise SHA256:", noise_hash)

    for state in STATES:
        path = DAY12 / (
            f"multiseed_seed{seed}_state{state:02d}.json"
        )

        group = load(path)

        assert group["schema_version"] == "day12_multiseed_v1"
        assert int(group["state_id"]) == state
        assert int(group["noise_seed"]) == seed
        assert group["noise_sha256"] == noise_hash

        assert (
            group["observation_fingerprints"]
            == observations[state]
        )

        records = group["records"]

        assert len(records) == 13
        assert group["condition_count"] == 13

        record_map = {
            record["condition_id"]: record
            for record in records
        }

        assert len(record_map) == 13
        assert set(record_map) == ALL_IDS

        actions = {}

        for condition_id, record in record_map.items():
            assert int(record["state_id"]) == state
            assert int(record["noise_seed"]) == seed
            assert record["noise_sha256"] == noise_hash
            assert int(record["active_tokens"]) <= 48

            predicted = action(record["action"])
            normalized = action(record["normalized_action"])

            actions[condition_id] = predicted

            token_hash = record["token_sha256"]
            text_hash = record["model_text_sha256"]

            if condition_id in token_reference:
                assert token_reference[condition_id] == (
                    token_hash,
                    int(record["active_tokens"]),
                )
                assert text_reference[condition_id] == text_hash
            else:
                token_reference[condition_id] = (
                    token_hash,
                    int(record["active_tokens"]),
                )
                text_reference[condition_id] = text_hash

            assert np.isfinite(normalized).all()

        # Both actual action vectors are independently compared.
        factual = actions[FACTUAL]
        repeat = actions[REPEAT]

        assert np.array_equal(factual, repeat)
        assert np.array_equal(
            factual,
            action(group["factual_action"]),
        )
        assert np.array_equal(
            repeat,
            action(group["factual_repeat_action"]),
        )

        assert group["factual_repeat_exact"] is True
        assert group["factual_repeat_action_l2"] == 0.0

        assert (
            token_reference[FACTUAL]
            == token_reference[REPEAT]
        )

        for condition_id in SURFACE:
            assert token_reference[condition_id][1] == 45

        # Verify all archived comparison metrics from action vectors.
        archived_comparisons = {
            item["condition_id"]: item
            for item in group["comparisons_to_factual"]
        }

        assert set(archived_comparisons) == set(COMPARISON_IDS)

        for condition_id in COMPARISON_IDS:
            calculated = difference_metrics(
                factual,
                actions[condition_id],
            )

            archived = archived_comparisons[condition_id]

            for metric in (
                "action_l2",
                "translation_l2",
                "rotation_l2",
                "gripper_abs_difference",
            ):
                assert_close(
                    calculated[metric],
                    archived[metric],
                    f"{seed}/{state}/{condition_id}/{metric}",
                )

            new_comparisons_verified += 1

        add_comparisons(
            seed,
            state,
            factual,
            actions,
            "new_full_action_and_noise_archive",
        )

        new_groups_verified += 1
        new_records_verified += len(records)
        new_repeats_verified += 1

        print(
            f"  State {state}: PASS "
            f"(13 records, 11 comparisons, exact repeat)"
        )


assert len(set(noise_hashes.values())) == 3

assert new_groups_verified == 10
assert new_records_verified == 130
assert new_comparisons_verified == 110
assert new_repeats_verified == 10
assert len(rows) == 165


# ============================================================
# Descriptive aggregation, respecting the paired structure.
# ============================================================

def mean_for(items, kind):
    values = [
        item["action_l2"]
        for item in items
        if item["kind"] == kind
    ]

    assert values

    return float(np.mean(values))


per_seed = {}

for seed in SEEDS:
    selected = [r for r in rows if r["seed"] == seed]

    semantic_mean = mean_for(selected, "semantic")
    surface_mean = mean_for(selected, "matched_surface")
    original_mean = mean_for(selected, "original_paraphrase")

    per_state = []

    for state in STATES:
        state_rows = [
            r for r in selected
            if r["state_id"] == state
        ]

        semantic = mean_for(state_rows, "semantic")
        surface = mean_for(state_rows, "matched_surface")

        per_state.append({
            "state_id": state,
            "semantic_mean": semantic,
            "surface_mean": surface,
            "semantic_minus_surface": semantic - surface,
        })

    per_seed[str(seed)] = {
        "semantic_mean": semantic_mean,
        "matched_surface_mean": surface_mean,
        "original_paraphrase_mean": original_mean,
        "semantic_minus_surface": semantic_mean - surface_mean,
        "states_semantic_below_surface": sum(
            r["semantic_minus_surface"] < 0
            for r in per_state
        ),
        "per_state": per_state,
    }


condition_summaries = {}

for condition_id in COMPARISON_IDS:
    values = [
        r["action_l2"]
        for r in rows
        if r["condition_id"] == condition_id
    ]

    assert len(values) == 15

    condition_summaries[condition_id] = {
        "mean": float(np.mean(values)),
        "population_std": float(np.std(values, ddof=0)),
        "num_paired_state_seed_groups": len(values),
    }


overall = {
    "semantic_mean": mean_for(rows, "semantic"),
    "matched_surface_mean": mean_for(rows, "matched_surface"),
    "original_paraphrase_mean": mean_for(
        rows,
        "original_paraphrase",
    ),
}

overall["semantic_minus_surface"] = (
    overall["semantic_mean"]
    - overall["matched_surface_mean"]
)


report = {
    "calendar_date": "2026-09-27",
    "experiment": "three_seed_reasoning_sensitivity_aggregation",
    "audit_passed": True,
    "new_groups_verified": new_groups_verified,
    "new_records_verified": new_records_verified,
    "new_comparisons_verified": new_comparisons_verified,
    "new_exact_repeats_verified": new_repeats_verified,
    "total_seed_state_groups": 15,
    "total_comparison_rows": len(rows),
    "noise_hashes": noise_hashes,
    "per_seed": per_seed,
    "per_condition": condition_summaries,
    "overall": overall,
    "comparison_rows": rows,
    "limitations": [
        "Five archived states from one LIBERO task are reused across seeds.",
        "Repeated states and controls are not independent population samples.",
        "The original seed combines previously audited Block 3 and Block 4 archives.",
        "Natural-language equivalence of all lexical controls is not established.",
        "Action sensitivity alone does not establish reasoning faithfulness.",
        "No new simulator rollouts or learned reasoning adapter are evaluated.",
    ],
}

destination = DAY12 / "03_multiseed_verified_aggregate.json"

destination.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)


print("\n" + "=" * 76)
print("INDEPENDENT VERIFICATION SUMMARY")
print("=" * 76)

print("New groups verified:", new_groups_verified)
print("New action records verified:", new_records_verified)
print("New action comparisons verified:", new_comparisons_verified)
print("New exact repeats verified:", new_repeats_verified)
print("Combined comparison rows:", len(rows))

for seed in SEEDS:
    summary = per_seed[str(seed)]

    print(f"\nSeed {seed}:")
    print("  Semantic mean:", summary["semantic_mean"])
    print("  Matched surface mean:", summary["matched_surface_mean"])
    print("  Original paraphrase mean:", summary["original_paraphrase_mean"])
    print("  Semantic - matched surface:", summary["semantic_minus_surface"])
    print(
        "  States semantic below surface:",
        summary["states_semantic_below_surface"],
        "/5",
    )

print("\nCombined three-seed means:")
print("  Semantic:", overall["semantic_mean"])
print("  Matched surface:", overall["matched_surface_mean"])
print("  Original paraphrase:", overall["original_paraphrase_mean"])
print("  Semantic - surface:", overall["semantic_minus_surface"])

print("\nPer-condition three-seed means:")

for condition_id, summary in condition_summaries.items():
    print(
        f"  {condition_id}: "
        f"{summary['mean']:.10f}"
    )

print("\nReport:", destination)
print("\nTHREE-SEED INDEPENDENT VERIFICATION: PASS")
