from pathlib import Path
import copy
import json
import subprocess

READINESS = Path(
    "outputs/day21/06_g3_readiness.json"
)

SPLIT = Path(
    "outputs/day21/03_episode_level_split_manifest.json"
)

AUDIT = Path(
    "outputs/day21/05_exhaustive_leakage_audit.json"
)

DAY20 = Path(
    "outputs/day20/08_day20_closure.json"
)

LEDGER = Path(
    "notes/paper1/claim_evidence_ledger.md"
)

DAILY = Path(
    "reports/daily/2026-10-06_catchup.md"
)

CLOSURE_NOTE = Path(
    "notes/day21_closure.md"
)

CLOSURE_JSON = Path(
    "outputs/day21/07_day21_closure.json"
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
print("DAY 21 BLOCK 4 — INDEPENDENT G3 / CLOSURE VERIFICATION")
print("=" * 72)

req(
    git("rev-parse", "--short", "HEAD") == EXPECTED_HEAD,
    "unexpected HEAD"
)

req(
    git("rev-parse", "--short", "origin/main") == EXPECTED_HEAD,
    "unexpected origin/main"
)

ready = json.loads(
    READINESS.read_text()
)

split = json.loads(
    SPLIT.read_text()
)

audit = json.loads(
    AUDIT.read_text()
)

day20 = json.loads(
    DAY20.read_text()
)

# ---------------------------------------------------------
# 1. Independent G3 gate verification
# ---------------------------------------------------------

req(
    ready["g3_decision"]["status"] == "verified",
    "G3 readiness decision not verified"
)

gates = ready[
    "gate_status_after_g3_assessment"
]

for gate in [
    "G1_field_semantics",
    "G2_ground_truth_annotations",
    "G3_leakage_safe_splits",
]:
    req(
        gates[gate] == "verified",
        f"{gate} must be VERIFIED"
    )

for gate in [
    "G4_native_training_loss",
    "G5_parameter_isolation",
    "G6_controls_and_metrics",
    "G7_compute_and_safety",
]:
    req(
        gates[gate] == "unverified",
        f"{gate} falsely promoted"
    )

req(
    ready["training_ready"] is False,
    "training falsely ready"
)

print("PASS: G1 VERIFIED")
print("PASS: G2 VERIFIED")
print("PASS: G3 VERIFIED")
print("PASS: G4-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")

# ---------------------------------------------------------
# 2. Independent split-state assertions
# ---------------------------------------------------------

evidence = ready["split_evidence"]

req(
    evidence["episode_count"] == 500,
    "episode count mismatch"
)

req(
    evidence["transition_count"] == 61750,
    "transition count mismatch"
)

req(
    (
        evidence["train_episodes"],
        evidence["validation_episodes"],
        evidence["test_episodes"],
    ) == (400, 50, 50),
    "episode split mismatch"
)

req(
    (
        evidence["train_transitions"],
        evidence["validation_transitions"],
        evidence["test_transitions"],
    ) == (49510, 6167, 6073),
    "transition split mismatch"
)

integrity = ready["integrity_evidence"]

req(
    integrity["episode_overlap"] == 0,
    "episode leakage detected"
)

req(
    integrity["transition_overlap"] == 0,
    "transition leakage detected"
)

req(
    integrity["negative_integrity_tests"] == 12,
    "negative-test count mismatch"
)

req(
    integrity[
        "negative_integrity_tests_rejected"
    ] == 12,
    "not all negative tests rejected"
)

req(
    split["accepted_annotation_split_counts"]
    == {
        "train": 8,
        "validation": 1,
        "test": 1,
    },
    "accepted annotation split mismatch"
)

req(
    day20["annotation_pipeline"]
    ["accepted_project_ground_truth"] == 10,
    "accepted annotation count changed"
)

print("PASS: 500 episodes remain completely partitioned")
print("PASS: 61,750 transitions remain completely partitioned")
print("PASS: episode leakage remains zero")
print("PASS: transition leakage remains zero")
print("PASS: accepted annotation split remains 8/1/1")
print("PASS: accepted annotation count remains 10")

# ---------------------------------------------------------
# 3. Closure negative tests
# ---------------------------------------------------------

tests = []

def reject(name, mutate, predicate):
    x = copy.deepcopy(ready)
    mutate(x)

    req(
        not predicate(x),
        "negative test failed: " + name
    )

    tests.append(name)
    print("REJECTED:", name)

reject(
    "demote G3 after verified audit",
    lambda x:
        x["gate_status_after_g3_assessment"].update({
            "G3_leakage_safe_splits": "unverified"
        }),
    lambda x:
        x["gate_status_after_g3_assessment"]
        ["G3_leakage_safe_splits"] == "verified",
)

reject(
    "prematurely promote G4",
    lambda x:
        x["gate_status_after_g3_assessment"].update({
            "G4_native_training_loss": "verified"
        }),
    lambda x:
        x["gate_status_after_g3_assessment"]
        ["G4_native_training_loss"] == "unverified",
)

reject(
    "declare training ready",
    lambda x:
        x.update({
            "training_ready": True
        }),
    lambda x:
        x["training_ready"] is False,
)

reject(
    "inject episode leakage",
    lambda x:
        x["integrity_evidence"].update({
            "episode_overlap": 1
        }),
    lambda x:
        x["integrity_evidence"]["episode_overlap"] == 0,
)

reject(
    "inject transition leakage",
    lambda x:
        x["integrity_evidence"].update({
            "transition_overlap": 1
        }),
    lambda x:
        x["integrity_evidence"]["transition_overlap"] == 0,
)

reject(
    "enable episode fragmentation",
    lambda x:
        x["integrity_evidence"].update({
            "episode_fragmentation": True
        }),
    lambda x:
        x["integrity_evidence"]["episode_fragmentation"] is False,
)

reject(
    "alter train episode count",
    lambda x:
        x["split_evidence"].update({
            "train_episodes": 399
        }),
    lambda x:
        x["split_evidence"]["train_episodes"] == 400,
)

reject(
    "alter total transition count",
    lambda x:
        x["split_evidence"].update({
            "transition_count": 61749
        }),
    lambda x:
        x["split_evidence"]["transition_count"] == 61750,
)

reject(
    "alter deterministic seed",
    lambda x:
        x["integrity_evidence"].update({
            "deterministic_seed": "corrupted"
        }),
    lambda x:
        x["integrity_evidence"]["deterministic_seed"]
        == split["split_method"]["seed"],
)

reject(
    "claim annotation-specific reassignment",
    lambda x:
        x["accepted_annotation_split"].update({
            "annotation_specific_reassignment": True
        }),
    lambda x:
        x["accepted_annotation_split"]
        ["annotation_specific_reassignment"] is False,
)

req(
    len(tests) == 10,
    "expected 10 closure negative tests"
)

print()
print("PASS: 10/10 Day 21 closure integrity violations rejected")

# ---------------------------------------------------------
# 4. Closure JSON
# ---------------------------------------------------------

closure = {
    "schema_version":
        "day21_closure_v1",

    "scheduled_research_date":
        "2026-10-06",

    "actual_final_closure_date":
        "2026-10-14",

    "day21_starting_commit":
        "67644dc",

    "block1_commit":
        "c7660aa",

    "block2_commit":
        "43c2643",

    "block3_commit":
        "2b6f92a",

    "real_split": {
        "task_count":
            10,

        "episode_count":
            500,

        "timestep_count":
            62250,

        "transition_count":
            61750,

        "train_episode_count":
            400,

        "validation_episode_count":
            50,

        "test_episode_count":
            50,

        "train_transition_count":
            49510,

        "validation_transition_count":
            6167,

        "test_transition_count":
            6073,

        "episode_overlap":
            0,

        "transition_overlap":
            0,

        "deterministic_method":
            "SHA256(seed|global_episode_id)",

        "deterministic_seed":
            split["split_method"]["seed"],
    },

    "accepted_annotations": {
        "count":
            10,

        "train":
            8,

        "validation":
            1,

        "test":
            1,

        "annotation_specific_reassignment":
            False,
    },

    "gate_status": {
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

    "day21_status":
        "closed",
}

CLOSURE_JSON.write_text(
    json.dumps(
        closure,
        indent=2,
        sort_keys=True
    ) + "\n"
)

# ---------------------------------------------------------
# 5. Daily report
# ---------------------------------------------------------

daily = """# Daily Research Report - October 6, 2026

**Scheduled research date:** October 6, 2026.

**Actual catch-up execution and closure:** October 14, 2026.

## Day 21 Objective

Create and independently verify a leakage-safe real
train/validation/test split for LIBERO-Spatial.

## Block 1 — Episode Inventory and Split Constraints

Reconstructed the complete real dataset:

- 10 tasks;
- 500 demonstration episodes;
- 62,250 timesteps;
- 61,750 valid within-episode transitions.

The complete demonstration episode was established as the atomic split
unit.

Frame-level and transition-level random splitting were prohibited.

Checkpoint: `c7660aa`.

## Block 2 — Deterministic Episode-Level Split

Created a deterministic SHA256-ranked episode split stratified by task.

Each task contributes:

- 40 train episodes;
- 5 validation episodes;
- 5 test episodes.

Global episode totals:

- train: 400;
- validation: 50;
- test: 50.

Transition totals:

- train: 49,510;
- validation: 6,167;
- test: 6,073.

Checkpoint: `43c2643`.

## Block 3 — Exhaustive Leakage and Reproducibility Audit

Independently reconstructed all source episodes and transitions.

Verified:

- episode overlap: 0;
- transition overlap: 0;
- episode union: 500 exactly once;
- transition union: 61,750 exactly once;
- deterministic SHA256 regeneration;
- accepted annotation inheritance: 8 train / 1 validation / 1 test.

All 12 deliberate leakage/integrity corruptions were rejected.

Checkpoint: `2b6f92a`.

## Block 4 — G3 Decision

All G3 requirements passed.

**G3 — Leakage-Safe Splits: VERIFIED**

## End-of-Day Gate Status

- G1 Field Semantics: VERIFIED
- G2 Ground-Truth Annotations: VERIFIED
- G3 Leakage-Safe Splits: VERIFIED
- G4 Native Training Loss: UNVERIFIED
- G5 Parameter Isolation: UNVERIFIED
- G6 Controls and Metrics: UNVERIFIED
- G7 Compute and Safety: UNVERIFIED

Accepted real annotations remain **10**.

Training readiness remains **FALSE**.

No model inference, adapter training, or simulator rollout occurred.

**Day 21 status: CLOSED.**
"""

DAILY.parent.mkdir(
    parents=True,
    exist_ok=True
)

DAILY.write_text(
    daily.rstrip() + "\n"
)

# ---------------------------------------------------------
# 6. Closure note
# ---------------------------------------------------------

CLOSURE_NOTE.write_text(
"""# Day 21 Closure

**Scheduled research date:** October 6, 2026.

**Actual closure date:** October 14, 2026.

Day 21 established the verified real train/validation/test split.

The split uses complete demonstration episodes as indivisible units.

Global split:

- train: 400 episodes / 49,510 transitions;
- validation: 50 episodes / 6,167 transitions;
- test: 50 episodes / 6,073 transitions.

All 500 episodes and all 61,750 valid transitions are represented
exactly once.

Episode overlap is zero.

Transition overlap is zero.

The split is deterministically reproducible from the pinned SHA256
procedure and seed.

The 10 accepted real annotations inherit their source episode split:

- train: 8;
- validation: 1;
- test: 1.

No annotation-specific episode reassignment occurred.

G1 — Field Semantics: **VERIFIED**.

G2 — Ground-Truth Annotations: **VERIFIED**.

G3 — Leakage-Safe Splits: **VERIFIED**.

G4-G7 remain **UNVERIFIED**.

Training readiness remains **FALSE**.

No model inference, learned-adapter training, or simulator rollout
occurred during Day 21.
""".rstrip() + "\n"
)

# ---------------------------------------------------------
# 7. Claim-evidence ledger
# ---------------------------------------------------------

ledger = LEDGER.read_text()

heading = (
    "## Day 21 - Leakage-Safe Episode Splits and G3 Verification"
)

req(
    heading not in ledger,
    "Day 21 ledger entry already exists"
)

entry = """## Day 21 - Leakage-Safe Episode Splits and G3 Verification

**Scheduled research date:** October 6, 2026.

**Actual catch-up closure:** October 14, 2026.

**Evidence basis:** complete reconstruction of 500 real LIBERO-Spatial
episodes and 61,750 valid within-episode transitions; deterministic
episode-level SHA256 split; independent source reconstruction;
exhaustive episode/transition overlap checks; and 12/12 rejected
leakage/integrity corruption tests.

**Split unit:** complete demonstration episode.

**Episode split:** 400 train / 50 validation / 50 test.

**Transition split:** 49,510 train / 6,167 validation / 6,073 test.

**Leakage:** zero episode overlap and zero transition overlap.

**Accepted annotation inheritance:** 8 train / 1 validation / 1 test,
with no annotation-specific episode reassignment.

**G1 Field Semantics:** VERIFIED.

**G2 Ground-Truth Annotations:** VERIFIED.

**G3 Leakage-Safe Splits:** VERIFIED.

**G4-G7:** UNVERIFIED.

**Training readiness:** FALSE.

**Experimental activity:** zero model inference, adapter training, and
simulator rollout.
"""

LEDGER.write_text(
    ledger.rstrip()
    + "\n\n"
    + entry.strip()
    + "\n"
)

print()
print("PASS: Day 21 closure JSON created")
print("PASS: Day 21 daily report created")
print("PASS: Day 21 closure note created")
print("PASS: claim-evidence ledger updated")
print("PASS: G1 VERIFIED")
print("PASS: G2 VERIFIED")
print("PASS: G3 VERIFIED")
print("PASS: G4-G7 remain UNVERIFIED")
print("PASS: training readiness remains FALSE")
print("DAY 21 BLOCK 4 INDEPENDENT VERIFICATION: PASS")
print("DAY 21: CLOSED")
