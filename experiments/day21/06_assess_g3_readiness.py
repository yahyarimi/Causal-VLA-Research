from pathlib import Path
import json
import subprocess

SPLIT = Path(
    "outputs/day21/03_episode_level_split_manifest.json"
)

AUDIT = Path(
    "outputs/day21/05_exhaustive_leakage_audit.json"
)

DAY20 = Path(
    "outputs/day20/08_day20_closure.json"
)

OUT_JSON = Path(
    "outputs/day21/06_g3_readiness.json"
)

OUT_NOTE = Path(
    "notes/day21_block4_g3_readiness.md"
)

EXPECTED_HEAD = "2b6f92a"

def req(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def git(*args):
    return subprocess.check_output(
        ["git", *args]
    ).decode().strip()

print("=" * 72)
print("DAY 21 BLOCK 4 — G3 LEAKAGE-SAFE SPLIT READINESS ASSESSMENT")
print("=" * 72)

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

split = json.loads(SPLIT.read_text())
audit = json.loads(AUDIT.read_text())
day20 = json.loads(DAY20.read_text())

# ---------------------------------------------------------
# 1. Preserve earlier verified gates
# ---------------------------------------------------------

req(
    day20["gate_status"]["G1_field_semantics"] == "verified",
    "G1 must remain VERIFIED"
)

req(
    day20["gate_status"]["G2_ground_truth_annotations"] == "verified",
    "G2 must remain VERIFIED"
)

req(
    day20["annotation_pipeline"]
    ["accepted_project_ground_truth"] == 10,
    "expected 10 accepted annotations"
)

# ---------------------------------------------------------
# 2. Split completeness
# ---------------------------------------------------------

summary = split["split_summary"]

req(
    summary["train"]["episode_count"] == 400,
    "train episode count mismatch"
)

req(
    summary["validation"]["episode_count"] == 50,
    "validation episode count mismatch"
)

req(
    summary["test"]["episode_count"] == 50,
    "test episode count mismatch"
)

req(
    summary["train"]["valid_transition_count"] == 49510,
    "train transition count mismatch"
)

req(
    summary["validation"]["valid_transition_count"] == 6167,
    "validation transition count mismatch"
)

req(
    summary["test"]["valid_transition_count"] == 6073,
    "test transition count mismatch"
)

req(
    split["completeness"]["assigned_episode_count"] == 500,
    "assigned episode count mismatch"
)

req(
    split["completeness"]["assigned_timestep_count"] == 62250,
    "assigned timestep count mismatch"
)

req(
    split["completeness"]
    ["assigned_valid_transition_count"] == 61750,
    "assigned transition count mismatch"
)

print("PASS: 500/500 episodes assigned")
print("PASS: 62,250/62,250 timesteps accounted for")
print("PASS: 61,750/61,750 transitions accounted for")
print("PASS: split episodes = 400 / 50 / 50")
print("PASS: split transitions = 49,510 / 6,167 / 6,073")

# ---------------------------------------------------------
# 3. Per-task stratification
# ---------------------------------------------------------

task_rows = split["task_split_summary"]

req(len(task_rows) == 10, "expected 10 task summaries")

for row in task_rows:
    req(
        row["split_episode_counts"] == {
            "train": 40,
            "validation": 5,
            "test": 5,
        },
        f"{row['task_file']}: per-task split mismatch"
    )

print("PASS: all 10 tasks preserve exact 40/5/5 episode split")

# ---------------------------------------------------------
# 4. Independent Block 3 leakage evidence
# ---------------------------------------------------------

leak = audit["leakage_results"]

for key in [
    "train_validation_episode_overlap",
    "train_test_episode_overlap",
    "validation_test_episode_overlap",
    "train_validation_transition_overlap",
    "train_test_transition_overlap",
    "validation_test_transition_overlap",
    "missing_episodes",
    "duplicate_episodes",
    "unknown_episodes",
    "unassigned_transitions",
    "duplicate_transition_memberships",
]:
    req(
        leak[key] == 0,
        f"leakage/integrity failure: {key}"
    )

req(
    audit["negative_integrity_tests"]["count"] == 12,
    "negative-test count mismatch"
)

req(
    audit["negative_integrity_tests"]["rejected"] == 12,
    "not all negative tests rejected"
)

print("PASS: episode overlap = 0")
print("PASS: transition overlap = 0")
print("PASS: missing/duplicate/unknown episodes = 0")
print("PASS: unassigned/duplicate transition membership = 0")
print("PASS: 12/12 leakage/integrity violations rejected")

# ---------------------------------------------------------
# 5. Determinism
# ---------------------------------------------------------

req(
    split["split_method"]["ranking_algorithm"]
    == "SHA256(seed|global_episode_id)",
    "deterministic method changed"
)

req(
    audit["verified_split"]["deterministic_method"]
    == "SHA256(seed|global_episode_id)",
    "audit deterministic method mismatch"
)

req(
    split["split_method"]["seed"]
    == audit["verified_split"]["deterministic_seed"],
    "deterministic seed mismatch"
)

req(
    split["split_method"]["atomic_unit"]
    == "complete demonstration episode",
    "split unit changed"
)

print("PASS: deterministic SHA256 method independently reproduced")
print("PASS: deterministic seed preserved")
print("PASS: atomic split unit remains complete episode")

# ---------------------------------------------------------
# 6. Accepted annotation inheritance
# ---------------------------------------------------------

accepted_counts = split[
    "accepted_annotation_split_counts"
]

req(
    accepted_counts == {
        "train": 8,
        "validation": 1,
        "test": 1,
    },
    "accepted annotation distribution mismatch"
)

req(
    audit["accepted_annotation_mapping"]
    ["mapping_verified"] is True,
    "accepted annotation mapping not verified"
)

req(
    audit["accepted_annotation_mapping"]
    ["annotation_specific_reassignment"] is False,
    "annotation-specific episode reassignment detected"
)

print("PASS: accepted annotation distribution = 8/1/1")
print("PASS: annotations inherit complete source-episode split")
print("PASS: no annotation-specific episode reassignment")

# ---------------------------------------------------------
# 7. Split-integrity design constraints
# ---------------------------------------------------------

constraints = split["leakage_constraints"]

req(
    constraints["episode_fragmentation"] is False,
    "episode fragmentation allowed"
)

req(
    constraints["frame_level_random_split"] is False,
    "frame-level random splitting allowed"
)

req(
    constraints["transition_level_random_split"] is False,
    "transition-level random splitting allowed"
)

req(
    constraints["cross_episode_transition"] is False,
    "cross-episode transition allowed"
)

req(
    constraints["all_transitions_inherit_episode_split"] is True,
    "transition inheritance rule missing"
)

print("PASS: episode fragmentation prohibited")
print("PASS: frame-level random splitting prohibited")
print("PASS: transition-level random splitting prohibited")
print("PASS: cross-episode transitions prohibited")

# ---------------------------------------------------------
# 8. G3 decision
# ---------------------------------------------------------

result = {
    "schema_version":
        "day21_block4_g3_readiness_v1",

    "scheduled_research_date":
        "2026-10-06",

    "actual_catchup_execution_date":
        "2026-10-14",

    "starting_commit":
        EXPECTED_HEAD,

    "split_evidence": {
        "task_count":
            10,

        "episode_count":
            500,

        "timestep_count":
            62250,

        "transition_count":
            61750,

        "train_episodes":
            400,

        "validation_episodes":
            50,

        "test_episodes":
            50,

        "train_transitions":
            49510,

        "validation_transitions":
            6167,

        "test_transitions":
            6073,

        "per_task_episode_split":
            {
                "train": 40,
                "validation": 5,
                "test": 5,
            },
    },

    "integrity_evidence": {
        "episode_overlap":
            0,

        "transition_overlap":
            0,

        "episode_fragmentation":
            False,

        "frame_level_random_split":
            False,

        "transition_level_random_split":
            False,

        "negative_integrity_tests":
            12,

        "negative_integrity_tests_rejected":
            12,

        "deterministic_method":
            "SHA256(seed|global_episode_id)",

        "deterministic_seed":
            split["split_method"]["seed"],
    },

    "accepted_annotation_split": {
        "train":
            8,

        "validation":
            1,

        "test":
            1,

        "annotation_specific_reassignment":
            False,
    },

    "g3_decision": {
        "gate":
            "G3_leakage_safe_splits",

        "status":
            "verified",

        "basis":
            "complete episode-level deterministic split with "
            "independently verified episode and transition disjointness, "
            "complete coverage, reproducibility, and corruption rejection",
    },

    "gate_status_after_g3_assessment": {
        "G1_field_semantics":
            "verified",

        "G2_ground_truth_annotations":
            "verified",

        "G3_leakage_safe_splits":
            "verified",

        "G4_native_training_loss":
            "unverified",

        "G5_parameter_isolation":
            "unverified",

        "G6_controls_and_metrics":
            "unverified",

        "G7_compute_and_safety":
            "unverified",
    },

    "training_ready":
        False,

    "activity": {
        "model_inferences":
            0,
        "training_steps":
            0,
        "simulator_actions":
            0,
    },
}

OUT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        sort_keys=True
    ) + "\n"
)

OUT_NOTE.write_text(
"""# Day 21 Block 4 — G3 Leakage-Safe Split Readiness

**Scheduled research date:** October 6, 2026.

**Actual catch-up execution:** October 14, 2026.

**Starting checkpoint:** `2b6f92a`.

## Verified real split

The complete 500-episode LIBERO-Spatial dataset is partitioned using
whole demonstration episodes.

Episode counts:

- train: 400;
- validation: 50;
- test: 50.

Each of the 10 tasks contributes exactly:

- 40 train episodes;
- 5 validation episodes;
- 5 test episodes.

## Transition accounting

All 61,750 valid transitions inherit their source episode's split.

- train: 49,510;
- validation: 6,167;
- test: 6,073.

No transition or episode appears in more than one split.

## Determinism

The split is reproducible from the pinned procedure:

`SHA256(seed | global_episode_id)`

where the global episode identity is:

`<task_file>::<demo_N>`

## Leakage audit

Independent Block 3 verification found:

- episode overlap: 0;
- transition overlap: 0;
- missing episodes: 0;
- duplicate episodes: 0;
- unknown episodes: 0;
- unassigned transitions: 0;
- duplicate transition memberships: 0.

All 12 deliberate leakage/integrity corruptions were rejected.

## Accepted annotations

The 10 accepted Day 20 annotations inherit their complete source
episode's deterministic split:

- train: 8;
- validation: 1;
- test: 1.

No episode was moved to improve annotation distribution.

## G3 decision

**G3 — Leakage-Safe Splits: VERIFIED**

The verified scope is the deterministic real episode-level
train/validation/test split.

## Remaining gates

G1: VERIFIED.

G2: VERIFIED.

G3: VERIFIED.

G4-G7: UNVERIFIED.

Training readiness: FALSE.

No model inference, adapter training, or simulator rollout occurred.
""".rstrip() + "\n"
)

print("PASS: complete leakage-safe split evidence satisfied")
print("PASS: deterministic reproducibility satisfied")
print("PASS: accepted-annotation inheritance satisfied")
print("PASS: G1 remains VERIFIED")
print("PASS: G2 remains VERIFIED")
print("PASS: G3 leakage-safe splits VERIFIED")
print("PASS: G4-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("PASS: zero inference/training/simulation")
print()
print("DAY 21 BLOCK 4 G3 READINESS ASSESSMENT: PASS")
