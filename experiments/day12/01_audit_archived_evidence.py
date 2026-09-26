"""
September 27 — Block 1

Independent integrity audit of September 26 evidence.

This script loads archived results and recomputes key
comparisons directly from saved action vectors.

No model is loaded.
No simulator is launched.
No existing artifact is modified.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DAY11 = ROOT / "outputs/day11"
DAY10 = ROOT / "outputs/day10/multistate_observations"
OUTPUT = ROOT / "outputs/day12"

OUTPUT.mkdir(parents=True, exist_ok=True)

REPORT_PATH = OUTPUT / "01_archived_evidence_audit.json"

FILES = {
    "single": "reasoning_conditioned_smolvla_inference.json",
    "multi": "multistate_reasoning_sensitivity.json",
    "matched": "multistate_matched_surface_controls.json",
    "preflight": "reasoning_interface_preflight_v2.json",
    "tokens": "reasoning_tokenization_audit_v2.json",
    "candidates": "extended_paraphrase_candidate_audit.json",
}

data = {
    key: json.loads((DAY11 / filename).read_text())
    for key, filename in FILES.items()
}

single = data["single"]
multi = data["multi"]
matched = data["matched"]

checks = []
limitations = []


def check(name, passed, detail=None):
    result = {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
    }
    checks.append(result)

    status = "PASS" if passed else "FAIL"
    message = f"{status} | {name}"

    if detail is not None:
        message += f" | {detail}"

    print(message)


def close(a, b, atol=1e-9):
    return bool(
        np.isclose(
            float(a),
            float(b),
            rtol=0.0,
            atol=atol,
        )
    )


def action(value):
    result = np.asarray(value, dtype=np.float32)

    if result.shape != (7,):
        raise ValueError(f"Invalid action shape: {result.shape}")

    if not np.isfinite(result).all():
        raise ValueError("Non-finite action detected.")

    return result


def metrics(reference, candidate):
    difference = (
        action(candidate).astype(np.float64)
        -
        action(reference).astype(np.float64)
    )

    return {
        "action_l2": float(np.linalg.norm(difference)),
        "translation_l2": float(np.linalg.norm(difference[:3])),
        "rotation_l2": float(np.linalg.norm(difference[3:6])),
        "gripper_abs_difference": float(abs(difference[6])),
    }


def image_hash(array):
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes()
    ).hexdigest()


SEMANTIC_IDS = {
    "target_entity_swap",
    "spatial_relation_reversal",
    "action_intention_reversal",
    "gripper_intention_change",
    "expected_state_change",
}

CONDITION_IDS = SEMANTIC_IDS | {
    "instruction_only",
    "factual_reasoning",
    "subtask_paraphrase_control",
    "factual_reasoning_repeat",
}

SURFACE_IDS = {
    "surface_q_advance",
    "surface_u_advance_gripper_open",
    "surface_g_prepared_grasp",
    "surface_g_ready_gripping",
    "surface_g_grasp_ready",
}

STATES = set(range(5))


print("=" * 78)
print("SEPTEMBER 27 — INDEPENDENT ARCHIVED-EVIDENCE AUDIT")
print("=" * 78)


# ============================================================
# 1. Preflight and tokenizer evidence
# ============================================================

preflight = data["preflight"]
tokens = data["tokens"]
candidates = data["candidates"]

check(
    "Compact reasoning preflight",
    preflight["aggregate"]["all_interventions_valid"]
    and len(preflight["intervention_records"]) == 6,
)

check(
    "Compact tokenization visibility",
    tokens["aggregate"][
        "all_reasoning_interventions_visible_in_token_sequence"
    ]
    and tokens["aggregate"]["tokenization_deterministic"],
)

check(
    "Six intervention token sequences archived",
    len(tokens["comparisons_to_factual"]) == 7,
    "Includes instruction-only comparison.",
)

check(
    "Extended candidate-audit coverage",
    len(candidates["records"]) == 32
    and candidates["aggregate"]["num_preferred_candidates"] == 12
    and candidates["aggregate"]["num_minimal_token_controls"] == 12,
)


# ============================================================
# 2. Noise integrity
# ============================================================

noise_hashes = {
    single["aggregate"]["noise_sha256"],
    multi["noise_sha256"],
    multi["aggregate"]["noise_sha256"],
    matched["aggregate"]["noise_sha256"],
}

noise_seeds = {
    int(single["aggregate"]["noise_seed"]),
    int(multi["noise_seed"]),
    int(matched["aggregate"]["noise_seed"]),
}

check(
    "Block 2–4 noise hashes agree",
    len(noise_hashes) == 1,
    sorted(noise_hashes),
)

check(
    "Block 2–4 noise seeds agree",
    noise_seeds == {20260924},
    sorted(noise_seeds),
)


# ============================================================
# 3. Block 3 record coverage
# ============================================================

multi_records = {}

for record in multi["records"]:
    key = (
        int(record["state_id"]),
        record["condition_id"],
    )

    if key in multi_records:
        raise RuntimeError(f"Duplicate Block 3 record: {key}")

    action(record["action"])
    multi_records[key] = record

expected_multi_keys = {
    (state, condition)
    for state in STATES
    for condition in CONDITION_IDS
}

check(
    "Block 3 complete 5 x 9 condition coverage",
    len(multi_records) == 45
    and set(multi_records) == expected_multi_keys,
    f"{len(multi_records)} unique records",
)

check(
    "Every Block 3 record uses fixed noise",
    all(
        record["noise_sha256"] == multi["noise_sha256"]
        and int(record["noise_seed"]) == 20260924
        for record in multi_records.values()
    ),
)


# ============================================================
# 4. Token consistency across states
# ============================================================

expected_tokens = {
    record["condition_id"]: record
    for record in tokens["records"]
}

token_consistent = True

for state in STATES:
    for condition in CONDITION_IDS:
        record = multi_records[(state, condition)]

        reference_id = (
            "factual_reasoning"
            if condition == "factual_reasoning_repeat"
            else condition
        )

        reference = expected_tokens[reference_id]

        if (
            record["token_sha256"]
            != reference["token_tensor"]["sha256"]
            or record["active_token_count"]
            != reference["active_token_count"]
            or record["active_token_count"] > 48
        ):
            token_consistent = False

check(
    "Block 3 token hashes/counts match v2 tokenizer audit",
    token_consistent,
)


# ============================================================
# 5. Independent observation-image verification
# ============================================================

state_summaries = {
    int(s["state_id"]): s
    for s in multi["state_summaries"]
}

observation_passes = 0

for state in STATES:
    path = DAY10 / f"task_00_state_{state:02d}.npz"

    if not path.is_file():
        continue

    with np.load(path, allow_pickle=False) as archive:
        agent_hash = image_hash(archive["agentview_image"])
        wrist_hash = image_hash(archive["wrist_image"])

    summary = state_summaries[state]

    if (
        agent_hash == summary["agentview_sha256"]
        and wrist_hash == summary["wrist_sha256"]
    ):
        observation_passes += 1

check(
    "Archived observation image hashes",
    observation_passes == 5,
    f"{observation_passes}/5 states",
)


# ============================================================
# 6. Independent Block 2 → Block 3 state-0 comparison
# ============================================================

single_records = {
    r["condition_id"]: r
    for r in single["records"]
}

cross_experiment_matches = 0

for condition in CONDITION_IDS:
    old = action(single_records[condition]["action"])
    new = action(multi_records[(0, condition)]["action"])

    cross_experiment_matches += int(np.array_equal(old, new))

check(
    "Block 2 vs Block 3 state-0 exact actions",
    cross_experiment_matches == 9,
    f"{cross_experiment_matches}/9 conditions",
)


# ============================================================
# 7. Independently recompute Block 3 metrics
# ============================================================

semantic_values = []
paraphrase_values = []
margins = []

repeat_passes = 0
state_metric_passes = 0

for state in sorted(STATES):
    factual = action(
        multi_records[(state, "factual_reasoning")]["action"]
    )

    repeated = action(
        multi_records[(state, "factual_reasoning_repeat")]["action"]
    )

    repeat_passes += int(np.array_equal(factual, repeated))

    paraphrase_l2 = metrics(
        factual,
        multi_records[
            (state, "subtask_paraphrase_control")
        ]["action"],
    )["action_l2"]

    paraphrase_values.append(paraphrase_l2)

    this_state_semantic = []

    for condition in sorted(SEMANTIC_IDS):
        candidate = multi_records[(state, condition)]["action"]

        calculated = metrics(factual, candidate)
        this_state_semantic.append(calculated["action_l2"])

        semantic_values.append(calculated["action_l2"])
        margins.append(calculated["action_l2"] - paraphrase_l2)

        archived = next(
            r
            for r in state_summaries[state]["comparisons"]
            if r["condition_id"] == condition
        )

        if not all(
            close(calculated[key], archived[key])
            for key in calculated
        ):
            raise RuntimeError(
                f"Block 3 metric disagreement: {state}, {condition}"
            )

    archived_state = state_summaries[state]

    if (
        close(
            np.mean(this_state_semantic),
            archived_state["semantic_action_l2_mean"],
        )
        and close(
            paraphrase_l2,
            archived_state["paraphrase_action_l2"],
        )
    ):
        state_metric_passes += 1

semantic_values = np.asarray(semantic_values, dtype=np.float64)
paraphrase_values = np.asarray(paraphrase_values, dtype=np.float64)
margins = np.asarray(margins, dtype=np.float64)

multi_agg = multi["aggregate"]

check(
    "Block 3 factual action repeats independently verified",
    repeat_passes == 5,
    f"{repeat_passes}/5 states",
)

check(
    "Block 3 state summaries independently verified",
    state_metric_passes == 5,
    f"{state_metric_passes}/5 states",
)

check(
    "Block 3 semantic global mean and population std",
    close(
        semantic_values.mean(),
        multi_agg["semantic_action_l2_global_mean"],
    )
    and close(
        semantic_values.std(ddof=0),
        multi_agg["semantic_action_l2_global_std"],
    ),
)

check(
    "Block 3 paraphrase global mean and population std",
    close(
        paraphrase_values.mean(),
        multi_agg["paraphrase_action_l2_state_mean"],
    )
    and close(
        paraphrase_values.std(ddof=0),
        multi_agg["paraphrase_action_l2_state_std"],
    ),
)

check(
    "Block 3 semantic-minus-paraphrase margins",
    close(
        margins.mean(),
        multi_agg["state_mean_margin_mean"],
    )
    and int(np.sum(margins < 0)) == 25
    and int(np.sum(margins > 0)) == 0,
)


# ============================================================
# 8. Independently recompute Block 4 surface metrics
#
# Block 3 factual action is used as the reference.
# Block 4 reports exact cross-run factual reproduction.
# ============================================================

matched_states = {
    int(s["state_id"]): s
    for s in matched["state_results"]
}

surface_values = []
surface_by_state = []
surface_by_condition = defaultdict(list)

surface_metrics_valid = True
reported_repeat_controls_valid = True

for state in sorted(STATES):
    archived_state = matched_states[state]

    factual = action(
        multi_records[(state, "factual_reasoning")]["action"]
    )

    controls = archived_state["surface_controls"]

    if {c["condition_id"] for c in controls} != SURFACE_IDS:
        surface_metrics_valid = False

    state_values = []

    for control in controls:
        calculated = metrics(factual, control["action"])

        for key in calculated:
            if not close(calculated[key], control[key]):
                surface_metrics_valid = False

        value = calculated["action_l2"]

        state_values.append(value)
        surface_values.append(value)

        surface_by_condition[
            control["condition_id"]
        ].append(value)

    surface_by_state.append(float(np.mean(state_values)))

    if not close(
        np.mean(state_values),
        archived_state["surface_action_l2_mean"],
    ):
        surface_metrics_valid = False

    if not (
        archived_state["cross_run_factual_exact"]
        and archived_state["within_run_factual_repeat_exact"]
        and close(archived_state["cross_run_factual_l2"], 0)
        and close(archived_state["within_run_factual_repeat_l2"], 0)
    ):
        reported_repeat_controls_valid = False

surface_values = np.asarray(surface_values, dtype=np.float64)

matched_agg = matched["aggregate"]

check(
    "Block 4 surface action metrics independently recomputed",
    surface_metrics_valid and len(surface_values) == 25,
    f"{len(surface_values)} action comparisons",
)

check(
    "Block 4 surface global mean and population std",
    close(
        surface_values.mean(),
        matched_agg["surface_action_l2_global_mean"],
    )
    and close(
        surface_values.std(ddof=0),
        matched_agg["surface_action_l2_global_std"],
    ),
)

candidate_summary_valid = all(
    close(
        np.mean(surface_by_condition[condition]),
        matched["candidate_summaries"][condition]["action_l2_mean"],
    )
    and close(
        np.std(surface_by_condition[condition], ddof=0),
        matched["candidate_summaries"][condition]["action_l2_std"],
    )
    for condition in SURFACE_IDS
)

check(
    "All five Block 4 candidate summaries independently verified",
    candidate_summary_valid,
)

check(
    "Block 4 repeat-control reports internally consistent",
    reported_repeat_controls_valid
    and matched_agg["cross_run_factual_exact_passes"] == 5
    and matched_agg["within_run_repeat_exact_passes"] == 5,
    "Reported flags; repeat action vectors were not separately archived.",
)

limitations.append(
    "Block 4 does not separately archive its newly generated factual "
    "and factual-repeat action vectors. Its repeat flags can be checked "
    "for internal consistency, but those two vectors cannot be compared "
    "independently from the Block 4 JSON alone."
)

limitations.append(
    "The archived JSON records fixed-noise hashes, not the complete "
    "underlying noise tensor. Noise identity is supported by the "
    "experiment implementation and recorded hashes."
)

limitations.append(
    "Semantic equivalence of surface phrases requires linguistic "
    "validation; matching concept IDs alone is insufficient."
)


# ============================================================
# 9. Compare group-level results
# ============================================================

semantic_mean = float(semantic_values.mean())
surface_mean = float(surface_values.mean())

state_semantic_means = np.asarray(
    [
        state_summaries[s]["semantic_action_l2_mean"]
        for s in sorted(STATES)
    ],
    dtype=np.float64,
)

state_surface_means = np.asarray(
    surface_by_state,
    dtype=np.float64,
)

check(
    "Block 4 overall semantic-minus-surface mean",
    close(
        semantic_mean - surface_mean,
        matched_agg["semantic_mean_minus_surface_mean"],
    ),
)

check(
    "Block 4 state-level direction counts",
    int(np.sum(state_semantic_means < state_surface_means)) == 5
    and int(np.sum(state_semantic_means > state_surface_means)) == 0,
)


# ============================================================
# Final report
# ============================================================

failures = [
    item["name"]
    for item in checks
    if not item["passed"]
]

report = {
    "calendar_date": "2026-09-27",
    "block": 1,
    "stage": "independent_archived_evidence_audit",
    "checks": checks,
    "num_checks": len(checks),
    "num_passed": len(checks) - len(failures),
    "num_failed": len(failures),
    "failures": failures,
    "recomputed": {
        "block3_semantic_mean": semantic_mean,
        "block3_semantic_population_std": float(
            semantic_values.std(ddof=0)
        ),
        "block3_paraphrase_mean": float(
            paraphrase_values.mean()
        ),
        "block3_negative_semantic_paraphrase_pairs": int(
            np.sum(margins < 0)
        ),
        "block4_matched_surface_mean": surface_mean,
        "block4_matched_surface_population_std": float(
            surface_values.std(ddof=0)
        ),
        "semantic_minus_matched_surface_mean": (
            semantic_mean - surface_mean
        ),
    },
    "limitations": limitations,
    "audit_passed": len(failures) == 0,
}

REPORT_PATH.write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("\n" + "=" * 78)
print("FINAL AUDIT SUMMARY")
print("=" * 78)

print("Checks:", len(checks))
print("Passed:", report["num_passed"])
print("Failed:", report["num_failed"])

print("Recomputed semantic mean:", semantic_mean)
print("Recomputed paraphrase mean:", paraphrase_values.mean())
print("Recomputed matched surface mean:", surface_mean)
print("Semantic - matched surface:", semantic_mean - surface_mean)

print("\nReport:", REPORT_PATH)

if failures:
    print("\nARCHIVED EVIDENCE AUDIT: FAIL")
    print("Failed checks:", failures)
    raise SystemExit(1)

print("\nARCHIVED EVIDENCE AUDIT: PASS")
